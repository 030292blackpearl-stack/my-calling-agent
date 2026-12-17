import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app
from app.models import CallRecord, ConversationTurn
from app.services.audio import (
    downsample_24k_to_8k,
    pcm16_to_ulaw,
    ulaw_to_pcm16,
    upsample_8k_to_16k,
)
from app.services.caller import build_voice_twiml
from app.services.store import AgentStore

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    test_store = AgentStore(db_path=str(tmp_path / "test_agent.db"))
    monkeypatch.setattr(main_module, "store", test_store)
    return test_store


def test_audio_roundtrip_and_resampling():
    # 160 samples at 8kHz = 20ms Twilio frame
    pcm_8k = bytes(320)
    ulaw = pcm16_to_ulaw(pcm_8k)
    assert len(ulaw) == 160

    decoded = ulaw_to_pcm16(ulaw)
    assert len(decoded) == 320

    pcm_16k = upsample_8k_to_16k(decoded)
    assert len(pcm_16k) == 640

    # 24kHz -> 8kHz (3x downsample)
    pcm_24k = bytes(960)
    down = downsample_24k_to_8k(pcm_24k)
    assert len(down) == 320


def test_settings_and_two_way_call_flow():
    res = client.post(
        "/api/settings/phone",
        json={
            "user_phone_number": "+14155551234",
            "urgency_threshold": 7,
            "call_mode": "simulator",
            "attention_rules": "Call me for critical outages and VIP messages.",
        },
    )
    assert res.status_code == 200
    assert res.json()["user_phone_number"] == "+14155551234"

    # Low urgency newsletter should not trigger a call
    noise_res = client.post(
        "/api/events",
        json={
            "source": "newsletter",
            "title": "Weekly Digest",
            "details": "Top 10 articles this week.",
            "force_call": False,
        },
    )
    assert noise_res.status_code == 200
    assert noise_res.json()["triage"]["should_call"] is False
    assert noise_res.json()["call"] is None

    # Critical alert should trigger a call
    urgent_res = client.post(
        "/api/events",
        json={
            "source": "server-monitor",
            "title": "Critical database outage",
            "details": "Primary DB is down.",
            "force_call": True,
        },
    )
    assert urgent_res.status_code == 200
    data = urgent_res.json()
    assert data["triage"]["should_call"] is True
    call_id = data["call"]["call_id"]

    # Turn 1: user asks a question (non-resolving)
    r1 = client.post(f"/api/calls/{call_id}/reply", json={"user_message": "What happened?"})
    assert r1.status_code == 200
    assert r1.json()["resolved"] is False

    # Turn 2: user acknowledges (resolving)
    r2 = client.post(f"/api/calls/{call_id}/reply", json={"user_message": "Got it, acknowledge."})
    assert r2.status_code == 200
    assert r2.json()["resolved"] is True
    assert r2.json()["call"]["status"] == "completed"


def test_twilio_twiml_modes():
    live_call = CallRecord(
        call_id="call-live-1",
        event_id="evt-1",
        phone_number="+14155551234",
        mode="twilio_live",
        spoken_briefing="Critical alert.",
        transcript=[ConversationTurn(role="agent", text="Critical alert.")],
    )
    twiml_live = build_voice_twiml(live_call)
    assert "<Connect>" in twiml_live
    assert "/ws/twilio-media/call-live-1" in twiml_live

    interactive_call = CallRecord(
        call_id="call-int-1",
        event_id="evt-1",
        phone_number="+14155551234",
        mode="twilio_interactive",
        spoken_briefing="Critical alert.",
        transcript=[ConversationTurn(role="agent", text="Critical alert.")],
    )
    twiml_int = build_voice_twiml(interactive_call)
    assert "<Gather" in twiml_int
    assert "/twilio/gather/call-int-1" in twiml_int


def test_ntfy_voice_mobile_call_page_and_decline():
    client.post(
        "/api/settings/phone",
        json={
            "user_phone_number": "",
            "ntfy_topic": "test-topic-123",
            "urgency_threshold": 7,
            "call_mode": "ntfy_voice",
            "attention_rules": "Call for urgent alerts.",
        },
    )
    res = client.post(
        "/api/events",
        json={
            "source": "monitor",
            "title": "Urgent alert",
            "details": "Service down.",
            "force_call": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["call"]["mode"] == "ntfy_voice"
    call_id = data["call"]["call_id"]
    assert data["call_url"] == f"/call/{call_id}"

    page = client.get(f"/call/{call_id}")
    assert page.status_code == 200
    assert "AI Phone Call" in page.text

    dec = client.post(f"/api/calls/{call_id}/decline")
    assert dec.status_code == 200
    assert dec.json()["call"]["user_decision"] == "Declined"


def test_hindi_language_setting_and_call():
    res = client.post(
        "/api/settings/phone",
        json={
            "user_phone_number": "",
            "ntfy_topic": "hindi-test-topic",
            "language": "hi-IN",
            "urgency_threshold": 7,
            "call_mode": "simulator",
            "attention_rules": "Call for urgent alerts.",
        },
    )
    assert res.status_code == 200
    assert res.json()["language"] == "hi-IN"

    evt = client.post(
        "/api/events",
        json={
            "source": "whatsapp",
            "title": "Urgent message",
            "details": "Client is waiting.",
            "force_call": True,
        },
    )
    assert evt.status_code == 200
    assert evt.json()["call"] is not None


def test_call_window_and_notification_batching():
    assert main_module._is_within_call_window("09:00", "21:00", "12:30") is True
    assert main_module._is_within_call_window("09:00", "21:00", "23:30") is False
    assert main_module._is_within_call_window("22:00", "07:00", "23:30") is True

    client.post(
        "/api/settings/phone",
        json={
            "user_phone_number": "",
            "ntfy_topic": "batch-topic",
            "language": "en-US",
            "urgency_threshold": 7,
            "min_notifications_to_call": 2,
            "call_window_start": "00:00",
            "call_window_end": "23:59",
            "call_mode": "simulator",
            "attention_rules": "Call for urgent alerts.",
        },
    )

    first = client.post(
        "/api/events",
        json={
            "source": "whatsapp",
            "title": "Urgent client ping 1",
            "details": "Critical alert 1",
            "force_call": False,
        },
    )
    assert first.status_code == 200
    assert first.json()["call"] is None
    assert first.json()["pending_count"] == 1
    assert "Waiting for 2 notifications" in first.json()["deferred_reason"]

    second = client.post(
        "/api/events",
        json={
            "source": "instagram",
            "title": "Urgent DM 2",
            "details": "Critical alert 2",
            "force_call": False,
        },
    )
    assert second.status_code == 200
    assert second.json()["call"] is not None
    assert second.json()["pending_count"] == 0
    assert "2 important updates" in second.json()["call"]["spoken_briefing"]


def test_call_executes_user_spoken_action():
    client.post(
        "/api/settings/phone",
        json={
            "user_phone_number": "",
            "ntfy_topic": "action-topic",
            "language": "en-US",
            "urgency_threshold": 7,
            "min_notifications_to_call": 1,
            "call_window_start": "00:00",
            "call_window_end": "23:59",
            "call_mode": "simulator",
            "attention_rules": "Call for urgent alerts.",
        },
    )
    evt = client.post(
        "/api/events",
        json={
            "source": "whatsapp",
            "title": "Urgent alert",
            "details": "Critical issue",
            "force_call": True,
        },
    )
    call_id = evt.json()["call"]["call_id"]

    reply = client.post(
        f"/api/calls/{call_id}/reply",
        json={"user_message": "Send me a summary note"},
    )
    assert reply.status_code == 200
    assert reply.json()["executed_action"] is not None
    assert len(reply.json()["call"]["executed_actions"]) == 1


