"""Executes real actions requested by the user during a 2-way AI phone call."""

import asyncio
import httpx

from app.models import CallRecord, TriageResult
from app.services.caller import place_outbound_call
from app.services.store import AgentStore


def _send_ntfy_note(topic: str, title: str, message: str) -> bool:
    if not topic.strip():
        return False
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.post(
                f"https://ntfy.sh/{topic.strip()}",
                content=message.encode("utf-8"),
                headers={"Title": title, "Priority": "default", "Tags": "white_check_mark"},
            )
            return resp.is_success
    except Exception:
        return False


async def _schedule_snooze_callback(
    store: AgentStore,
    original_call: CallRecord,
    delay_seconds: int,
    ntfy_topic: str,
) -> None:
    await asyncio.sleep(delay_seconds)
    cfg = store.get_settings()
    triage = TriageResult(
        should_call=True,
        urgency_score=9,
        reason="Scheduled snooze callback requested by user.",
        spoken_briefing=f"Hi, calling you back as requested after your snooze. Reminder: {original_call.spoken_briefing}",
        suggested_actions=original_call.suggested_actions,
    )
    place_outbound_call(
        store=store,
        event_id=original_call.event_id,
        phone_number=cfg.user_phone_number,
        mode=cfg.call_mode,
        triage=triage,
        ntfy_topic=ntfy_topic or cfg.ntfy_topic,
    )


def execute_call_action(
    store: AgentStore,
    call: CallRecord,
    action_type: str,
    snooze_minutes: int,
    action_note: str,
    ntfy_topic: str,
) -> str | None:
    """Execute the requested action and return a human-readable confirmation string."""
    if action_type == "none":
        return None

    if action_type == "acknowledge":
        note = action_note or "Acknowledged by user on call"
        return f"Acknowledged: {note}"

    if action_type == "snooze":
        mins = max(1, min(snooze_minutes or 30, 180))
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_schedule_snooze_callback(store, call, mins * 60, ntfy_topic))
            return f"Scheduled callback in {mins} minute(s)"
        except RuntimeError:
            return f"Snooze {mins}m recorded (callback requires async server)"

    if action_type == "escalate":
        msg = action_note or f"Escalated from call {call.call_id}: {call.spoken_briefing}"
        sent = _send_ntfy_note(ntfy_topic, "Escalated Alert", msg)
        return f"Escalated ({'ntfy sent' if sent else 'logged'})"

    if action_type == "send_summary":
        transcript_text = "\n".join(f"{t.role.upper()}: {t.text}" for t in call.transcript)
        msg = action_note or transcript_text
        sent = _send_ntfy_note(ntfy_topic, "AI Call Summary", msg)
        return f"Summary sent ({'ntfy sent' if sent else 'logged'})"

    return f"Action logged: {action_type}"
