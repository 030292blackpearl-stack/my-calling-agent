import uuid
import httpx
from twilio.rest import Client
from twilio.twiml.voice_response import Connect, Gather, Stream, VoiceResponse

from app.config import settings
from app.models import CallRecord, ConversationTurn, TriageResult
from app.services.store import AgentStore


def send_ntfy_ring(topic: str, call_id: str, briefing: str) -> bool:
    """Send a high-priority push notification via ntfy.sh to ring the user's phone."""
    if not topic.strip():
        return False
    base = settings.public_base_url.rstrip("/")
    call_url = f"{base}/call/{call_id}"
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.post(
                f"https://ntfy.sh/{topic.strip()}",
                content=briefing.encode("utf-8"),
                headers={
                    "Title": "Incoming AI Call",
                    "Priority": "max",
                    "Tags": "telephone_receiver,rotating_light",
                    "Click": call_url,
                    "Actions": f"view, Answer Call, {call_url}, clear=true",
                },
            )
            return resp.is_success
    except Exception:
        return False


def _twilio_configured() -> bool:
    return bool(
        settings.twilio_account_sid.strip()
        and settings.twilio_auth_token.strip()
        and settings.twilio_from_number.strip()
    )


def place_outbound_call(
    store: AgentStore,
    event_id: str,
    phone_number: str,
    mode: str,
    triage: TriageResult,
    ntfy_topic: str = "",
) -> tuple[CallRecord, bool]:
    """Create a call record and initiate an outbound call. Returns (call, ntfy_sent)."""
    call_id = str(uuid.uuid4())
    call = CallRecord(
        call_id=call_id,
        event_id=event_id,
        phone_number=phone_number or (f"ntfy:{ntfy_topic}" if mode == "ntfy_voice" else "simulator-browser"),
        mode=mode,
        status="ringing",
        spoken_briefing=triage.spoken_briefing,
        suggested_actions=triage.suggested_actions,
        transcript=[ConversationTurn(role="agent", text=triage.spoken_briefing)],
    )

    if mode == "ntfy_voice":
        sent = send_ntfy_ring(ntfy_topic, call_id, triage.spoken_briefing)
        return store.create_call(call), sent

    if mode in ("twilio_interactive", "twilio_live"):
        if not phone_number:
            call.status = "failed"
            call.user_decision = "Missing USER_PHONE_NUMBER"
            return store.create_call(call), False
        if not _twilio_configured():
            call.status = "failed"
            call.user_decision = "Twilio credentials not configured in .env"
            return store.create_call(call), False

        client = Client(settings.twilio_account_sid.strip(), settings.twilio_auth_token.strip())
        base = settings.public_base_url.rstrip("/")
        twilio_call = client.calls.create(
            to=phone_number,
            from_=settings.twilio_from_number.strip(),
            url=f"{base}/twilio/voice/{call_id}",
            status_callback=f"{base}/twilio/status/{call_id}",
            status_callback_event=["initiated", "ringing", "answered", "completed"],
        )
        call.twilio_call_sid = twilio_call.sid

    return store.create_call(call), False


def build_voice_twiml(call: CallRecord) -> str:
    """Return TwiML when the user picks up the Twilio call."""
    response = VoiceResponse()
    base = settings.public_base_url.rstrip("/")

    if call.mode == "twilio_live":
        ws_base = base.replace("https://", "wss://").replace("http://", "ws://")
        connect = Connect()
        connect.stream(url=f"{ws_base}/ws/twilio-media/{call.call_id}")
        response.append(connect)
        return str(response)

    # Default 2-way interactive Twilio mode using speech recognition + Gemini
    gather = Gather(
        input="speech dtmf",
        action=f"{base}/twilio/gather/{call.call_id}",
        method="POST",
        speech_timeout="auto",
        language="en-US",
    )
    gather.say(call.spoken_briefing, voice="Polly.Joanna")
    response.append(gather)
    response.say("I didn't hear a response. Calling you back if this remains urgent. Goodbye.", voice="Polly.Joanna")
    return str(response)


def build_gather_twiml(call_id: str, agent_reply: str, resolved: bool) -> str:
    """Return TwiML for the next turn of a 2-way interactive Twilio call."""
    response = VoiceResponse()
    base = settings.public_base_url.rstrip("/")

    if resolved:
        response.say(agent_reply, voice="Polly.Joanna")
        response.hangup()
        return str(response)

    gather = Gather(
        input="speech dtmf",
        action=f"{base}/twilio/gather/{call_id}",
        method="POST",
        speech_timeout="auto",
        language="en-US",
    )
    gather.say(agent_reply, voice="Polly.Joanna")
    response.append(gather)
    response.say("Thank you, goodbye.", voice="Polly.Joanna")
    response.hangup()
    return str(response)
