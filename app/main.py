import asyncio
import base64
import json
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

from app.config import settings
from app.models import CallRecord, CallReplyIn, ConversationTurn, PhoneSettingsIn, UpdateEventIn
from app.services.actions import execute_call_action
from app.services.audio import downsample_24k_to_8k, pcm16_to_ulaw, ulaw_to_pcm16, upsample_8k_to_16k
from app.services.caller import build_gather_twiml, build_voice_twiml, place_outbound_call
from app.services.store import AgentStore
from app.services.triage import evaluate_event, generate_call_reply, has_live_gemini_key

app = FastAPI(title="AI Attention Caller Agent", version="1.0.0")
store = AgentStore()

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/call/{call_id}", response_class=HTMLResponse)
def mobile_call_page(call_id: str) -> HTMLResponse:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    html_file = STATIC_DIR / "call.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "gemini_configured": has_live_gemini_key(),
        "call_mode": store.get_settings().call_mode,
    }


@app.get("/api/settings", response_model=PhoneSettingsIn)
def get_settings() -> PhoneSettingsIn:
    return store.get_settings()


@app.post("/api/settings/phone", response_model=PhoneSettingsIn)
def update_phone_settings(payload: PhoneSettingsIn) -> PhoneSettingsIn:
    return store.update_settings(payload)


def _is_within_call_window(start_hhmm: str, end_hhmm: str, now_hhmm: str | None = None) -> bool:
    """Check if current local time HH:MM falls inside [start_hhmm, end_hhmm]."""
    current = now_hhmm or datetime.now().strftime("%H:%M")
    if start_hhmm <= end_hhmm:
        return start_hhmm <= current <= end_hhmm
    # Overnight window (e.g. 22:00 to 07:00)
    return current >= start_hhmm or current <= end_hhmm


@app.post("/api/events")
def ingest_event(event: UpdateEventIn) -> dict:
    """Receive an update, evaluate urgency, respect call window & notification threshold, and call if ready."""
    cfg = store.get_settings()
    triage = evaluate_event(
        event=event,
        attention_rules=cfg.attention_rules,
        urgency_threshold=cfg.urgency_threshold,
        language=cfg.language,
    )
    event_id = store.save_event(event, triage)

    call: CallRecord | None = None
    ntfy_sent = False
    deferred_reason: str | None = None
    pending_count = store.count_pending_notifications()

    if triage.should_call:
        in_window = _is_within_call_window(cfg.call_window_start, cfg.call_window_end)
        if not event.force_call and not in_window:
            pending_count = store.add_pending_notification(event_id, event.source, event.title, event.details)
            deferred_reason = (
                f"Outside call window ({cfg.call_window_start}-{cfg.call_window_end}). "
                f"Queued ({pending_count} pending)."
            )
        else:
            if not event.force_call and cfg.min_notifications_to_call > 1:
                pending_count = store.add_pending_notification(event_id, event.source, event.title, event.details)
                if pending_count < cfg.min_notifications_to_call:
                    deferred_reason = (
                        f"Waiting for {cfg.min_notifications_to_call} notifications "
                        f"({pending_count}/{cfg.min_notifications_to_call} received)."
                    )
                else:
                    batched = store.pop_all_pending_notifications()
                    if len(batched) > 1:
                        titles = "; ".join(f"{b['source']}: {b['title']}" for b in batched)
                        triage.spoken_briefing = (
                            f"You have {len(batched)} important updates: {titles}. "
                            + triage.spoken_briefing
                        )
                    pending_count = 0
            else:
                store.pop_all_pending_notifications()
                pending_count = 0

            if not deferred_reason:
                call, ntfy_sent = place_outbound_call(
                    store=store,
                    event_id=event_id,
                    phone_number=cfg.user_phone_number,
                    mode=cfg.call_mode,
                    triage=triage,
                    ntfy_topic=cfg.ntfy_topic,
                )

    return {
        "event_id": event_id,
        "triage": triage.model_dump(),
        "call": call.model_dump() if call else None,
        "call_url": f"/call/{call.call_id}" if call else None,
        "ntfy_sent": ntfy_sent,
        "deferred_reason": deferred_reason,
        "pending_count": pending_count,
    }


@app.get("/api/events")
def list_events() -> list[dict]:
    return store.list_events()


@app.get("/api/calls", response_model=list[CallRecord])
def list_calls() -> list[CallRecord]:
    return store.list_calls()


@app.get("/api/calls/{call_id}", response_model=CallRecord)
def get_call(call_id: str) -> CallRecord:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    return call


@app.post("/api/calls/{call_id}/reply")
def reply_to_call(call_id: str, payload: CallReplyIn) -> dict:
    """Two-way conversational turn for simulator (or external UI) calls."""
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")

    if call.status == "ringing":
        call.status = "in_progress"

    cfg = store.get_settings()
    decision = generate_call_reply(
        spoken_briefing=call.spoken_briefing,
        suggested_actions=call.suggested_actions,
        transcript=call.transcript,
        user_message=payload.user_message,
        language=cfg.language,
    )

    call.transcript.append(ConversationTurn(role="user", text=payload.user_message))
    call.transcript.append(ConversationTurn(role="agent", text=decision.agent_reply))

    executed_action = execute_call_action(
        store=store,
        call=call,
        action_type=decision.action_type,
        snooze_minutes=decision.snooze_minutes,
        action_note=decision.action_note,
        ntfy_topic=cfg.ntfy_topic,
    )
    if executed_action:
        call.executed_actions.append(executed_action)

    if decision.resolved:
        call.status = "completed"
        call.user_decision = decision.decision or "Completed"

    store.update_call(call)
    return {
        "call": call.model_dump(),
        "agent_reply": decision.agent_reply,
        "resolved": decision.resolved,
        "decision": decision.decision,
        "executed_action": executed_action,
    }


@app.post("/api/calls/{call_id}/decline")
def decline_call(call_id: str) -> dict:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    call.status = "completed"
    if not call.user_decision:
        call.user_decision = "Declined"
    store.update_call(call)
    return {"call": call.model_dump()}


@app.post("/api/calls/{call_id}/end")
def end_call(call_id: str) -> dict:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    call.status = "completed"
    if not call.user_decision:
        call.user_decision = "Ended by user"
    store.update_call(call)
    return {"call": call.model_dump()}


# === Twilio Webhooks ===


@app.post("/twilio/voice/{call_id}")
def twilio_voice_webhook(call_id: str) -> Response:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    call.status = "in_progress"
    store.update_call(call)
    twiml = build_voice_twiml(call)
    return Response(content=twiml, media_type="application/xml")


@app.post("/twilio/gather/{call_id}")
def twilio_gather_webhook(
    call_id: str,
    SpeechResult: str = Form(default=""),
    Digits: str = Form(default=""),
) -> Response:
    call = store.get_call(call_id)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")

    cfg = store.get_settings()
    user_input = SpeechResult.strip() or f"Keypad {Digits.strip()}"
    decision = generate_call_reply(
        spoken_briefing=call.spoken_briefing,
        suggested_actions=call.suggested_actions,
        transcript=call.transcript,
        user_message=user_input,
        language=cfg.language,
    )

    call.transcript.append(ConversationTurn(role="user", text=user_input))
    call.transcript.append(ConversationTurn(role="agent", text=decision.agent_reply))

    executed_action = execute_call_action(
        store=store,
        call=call,
        action_type=decision.action_type,
        snooze_minutes=decision.snooze_minutes,
        action_note=decision.action_note,
        ntfy_topic=cfg.ntfy_topic,
    )
    if executed_action:
        call.executed_actions.append(executed_action)

    if decision.resolved:
        call.status = "completed"
        call.user_decision = decision.decision or "Completed"

    store.update_call(call)
    twiml = build_gather_twiml(call_id, decision.agent_reply, decision.resolved)
    return Response(content=twiml, media_type="application/xml")


@app.post("/twilio/status/{call_id}")
def twilio_status_webhook(call_id: str, CallStatus: str = Form(default="")) -> dict:
    call = store.get_call(call_id)
    if call and CallStatus.lower() in ("completed", "busy", "no-answer", "failed", "canceled"):
        call.status = "completed" if CallStatus.lower() == "completed" else "failed"
        store.update_call(call)
    return {"ok": True}


@app.websocket("/ws/twilio-media/{call_id}")
async def twilio_media_stream(websocket: WebSocket, call_id: str) -> None:
    """Real-time 2-way audio bridge between Twilio Media Streams and Gemini Live API."""
    await websocket.accept()
    call = store.get_call(call_id)
    if not call or not has_live_gemini_key():
        await websocket.close(code=1008)
        return

    client = genai.Client(api_key=settings.gemini_api_key.strip())
    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=(
            "You are a concise, natural-sounding AI assistant calling the user about an urgent update. "
            f"Start immediately by delivering this briefing: {call.spoken_briefing} "
            f"Available actions: {', '.join(call.suggested_actions)}. "
            "Have a natural 2-way conversation, answer any follow-up questions briefly, and confirm their decision."
        ),
    )

    stream_sid: str | None = None

    try:
        async with client.aio.live.connect(model=settings.gemini_live_model, config=live_config) as session:
            # Prompt Gemini to speak the initial briefing as soon as the call connects
            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text="The user just picked up the phone. Greet them and deliver the briefing now.")],
                ),
                turn_complete=True,
            )

            async def twilio_to_gemini() -> None:
                nonlocal stream_sid
                while True:
                    raw = await websocket.receive_text()
                    msg = json.loads(raw)
                    event_type = msg.get("event")
                    if event_type == "start":
                        stream_sid = msg["start"]["streamSid"]
                    elif event_type == "media":
                        ulaw_bytes = base64.b64decode(msg["media"]["payload"])
                        pcm_8k = ulaw_to_pcm16(ulaw_bytes)
                        pcm_16k = upsample_8k_to_16k(pcm_8k)
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_16k, mime_type="audio/pcm;rate=16000")
                        )
                    elif event_type == "stop":
                        break

            async def gemini_to_twilio() -> None:
                async for response in session.receive():
                    server_content = getattr(response, "server_content", None)
                    if not server_content:
                        continue
                    if getattr(server_content, "interrupted", False) and stream_sid:
                        await websocket.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))
                        continue
                    model_turn = getattr(server_content, "model_turn", None)
                    if not model_turn:
                        continue
                    for part in model_turn.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and inline.data and stream_sid:
                            pcm_8k = downsample_24k_to_8k(inline.data)
                            ulaw_bytes = pcm16_to_ulaw(pcm_8k)
                            payload = base64.b64encode(ulaw_bytes).decode("ascii")
                            await websocket.send_text(
                                json.dumps(
                                    {
                                        "event": "media",
                                        "streamSid": stream_sid,
                                        "media": {"payload": payload},
                                    }
                                )
                            )

            await asyncio.gather(twilio_to_gemini(), gemini_to_twilio())
    except WebSocketDisconnect:
        pass
    finally:
        call.status = "completed"
        store.update_call(call)
