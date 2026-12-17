from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class UpdateEventIn(BaseModel):
    """Incoming update/alert payload from any external system or user."""

    source: str = Field(..., description="Origin of the update, e.g. github, email, server, calendar")
    title: str = Field(..., description="Short summary of the update")
    details: str = Field(..., description="Full context or message body")
    metadata: dict[str, Any] = Field(default_factory=dict)
    force_call: bool = Field(
        default=False,
        description="If true, bypass urgency threshold and call immediately",
    )


class TriageResult(BaseModel):
    """Structured decision from Gemini on whether to call the user."""

    should_call: bool = Field(
        description="True if this update requires immediate phone attention from the user."
    )
    urgency_score: int = Field(
        ge=1,
        le=10,
        description="Urgency from 1 (noise/newsletter) to 10 (critical outage or urgent deadline).",
    )
    reason: str = Field(description="Brief explanation of why this should or should not trigger a call.")
    spoken_briefing: str = Field(
        description="A natural, concise 2-3 sentence spoken greeting and briefing for the phone call."
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description="2-3 short actions the user can choose during the call (e.g. Acknowledge, Snooze 30m, Escalate).",
    )


class ConversationTurn(BaseModel):
    role: Literal["agent", "user"]
    text: str
    timestamp: str = Field(default_factory=utc_now_iso)


class CallRecord(BaseModel):
    call_id: str
    event_id: str
    phone_number: str
    mode: str
    status: Literal["ringing", "in_progress", "completed", "failed"] = "ringing"
    spoken_briefing: str
    suggested_actions: list[str] = Field(default_factory=list)
    transcript: list[ConversationTurn] = Field(default_factory=list)
    user_decision: str | None = None
    executed_actions: list[str] = Field(default_factory=list)
    twilio_call_sid: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class PhoneSettingsIn(BaseModel):
    user_phone_number: str = Field(default="", description="Phone number in E.164 format, e.g. +14155551234")
    ntfy_topic: str = Field(default="", description="Private ntfy.sh topic name for free phone push-to-ring alerts")
    avatar_url: str = Field(default="", description="Optional URL for user/caller picture on the call screen")
    language: Literal["en-US", "hi-IN", "hinglish"] = Field(
        default="en-US",
        description="Preferred spoken language for the AI call (English, Hindi, or Hinglish)",
    )
    urgency_threshold: int = Field(default=7, ge=1, le=10)
    min_notifications_to_call: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Number of attention-worthy notifications required before placing a call",
    )
    call_window_start: str = Field(default="00:00", description="Earliest time (HH:MM 24h) to place calls")
    call_window_end: str = Field(default="23:59", description="Latest time (HH:MM 24h) to place calls")
    call_mode: Literal["ntfy_voice", "simulator", "twilio_interactive", "twilio_live"] = "ntfy_voice"
    attention_rules: str = Field(
        default="Call me for production outages, security alerts, urgent VIP/client messages, and imminent deadlines. Ignore newsletters, promotional emails, and routine notifications."
    )


class CallReplyIn(BaseModel):
    user_message: str = Field(..., min_length=1)
