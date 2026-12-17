import json
from typing import Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from app.config import settings
from app.models import ConversationTurn, TriageResult, UpdateEventIn


class CallReplyDecision(BaseModel):
    agent_reply: str = Field(description="Natural, concise spoken response to the user (1-2 sentences).")
    resolved: bool = Field(
        description="True if the user has clearly decided on an action or asked to end the call."
    )
    decision: str | None = Field(
        default=None,
        description="Short summary of the user's decision if resolved, e.g. 'Acknowledged', 'Snoozed 30m', 'Escalated'.",
    )
    action_type: Literal["none", "acknowledge", "snooze", "escalate", "send_summary"] = Field(
        default="none",
        description="Concrete action to execute based on what the user asked during the call.",
    )
    snooze_minutes: int = Field(
        default=30,
        description="If action_type is 'snooze', number of minutes until callback.",
    )
    action_note: str = Field(
        default="",
        description="Optional note or summary for escalate/send_summary/acknowledge.",
    )


def has_live_gemini_key() -> bool:
    key = settings.gemini_api_key.strip()
    return bool(key and key != "your_gemini_api_key_here")


def _get_client() -> genai.Client:
    return genai.Client(api_key=settings.gemini_api_key.strip())


def _language_instruction(language: str) -> str:
    if language == "hi-IN":
        return "Write spoken_briefing, suggested_actions, and agent_reply in natural, polite spoken Hindi (Devanagari script)."
    if language == "hinglish":
        return "Write spoken_briefing, suggested_actions, and agent_reply in natural conversational Hinglish (Hindi + English using Roman script)."
    return "Write spoken_briefing, suggested_actions, and agent_reply in natural English."


def evaluate_event(
    event: UpdateEventIn,
    attention_rules: str,
    urgency_threshold: int,
    language: str = "en-US",
) -> TriageResult:
    """Use Gemini to decide whether an incoming update requires a phone call."""
    if not has_live_gemini_key():
        return _fallback_triage(event, urgency_threshold, language)

    client = _get_client()
    lang_hint = _language_instruction(language)
    prompt = f"""
You are an executive AI assistant deciding whether to call the user's phone right now.

User's attention rules:
{attention_rules}

Urgency threshold for calling: {urgency_threshold} out of 10.
(Only set should_call=true if urgency_score >= {urgency_threshold} OR force_call is true.)

Language requirement:
{lang_hint}

Incoming update:
- Source: {event.source}
- Title: {event.title}
- Details: {event.details}
- Metadata: {json.dumps(event.metadata)}
- Force call: {event.force_call}

Instructions:
1. Score urgency from 1 to 10 based on the user's attention rules.
2. If urgency_score >= {urgency_threshold} or force_call is true, set should_call=true.
3. Write spoken_briefing as a natural, friendly, concise phone greeting (2-3 sentences max, no markdown or bullet points) that immediately states why you are calling and asks how they want to proceed.
4. Provide 2-3 short suggested_actions.
""".strip()

    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TriageResult,
                temperature=0.2,
            ),
        )
        result = TriageResult.model_validate_json(response.text)
    except Exception as exc:
        fallback = _fallback_triage(event, urgency_threshold, language)
        fallback.reason = f"Gemini API error ({exc}); used fallback triage."
        return fallback

    if event.force_call:
        result.should_call = True
    else:
        result.should_call = result.urgency_score >= urgency_threshold
    return result


def generate_call_reply(
    spoken_briefing: str,
    suggested_actions: list[str],
    transcript: list[ConversationTurn],
    user_message: str,
    language: str = "en-US",
) -> CallReplyDecision:
    """Generate the agent's next spoken turn during an active phone call."""
    if not has_live_gemini_key():
        return _fallback_reply(user_message, language)

    client = _get_client()
    lang_hint = _language_instruction(language)
    history_text = "\n".join(f"{t.role.upper()}: {t.text}" for t in transcript)
    prompt = f"""
You are on a live phone call with the user. Keep your responses natural, concise, and easy to hear (1-2 sentences, no markdown).
{lang_hint}

Original briefing: {spoken_briefing}
Suggested actions: {', '.join(suggested_actions)}

Conversation so far:
{history_text}
USER: {user_message}

Respond to the user.
- If they ask to snooze or call back later (e.g. "call me in 10 minutes", "snooze"), set action_type="snooze", snooze_minutes=<number>, resolved=true.
- If they ask to send a summary / note / message, set action_type="send_summary", action_note=<summary>, resolved=true.
- If they ask to escalate, set action_type="escalate", action_note=<reason>, resolved=true.
- If they acknowledge / approve / confirm / say goodbye, set action_type="acknowledge", resolved=true.
- Otherwise set action_type="none", resolved=false and answer their question concisely.
""".strip()

    try:
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CallReplyDecision,
                temperature=0.3,
            ),
        )
        return CallReplyDecision.model_validate_json(response.text)
    except Exception:
        return _fallback_reply(user_message, language)


def _fallback_triage(event: UpdateEventIn, urgency_threshold: int, language: str = "en-US") -> TriageResult:
    """Deterministic fallback when GEMINI_API_KEY is not configured yet."""
    text = f"{event.title} {event.details}".lower()
    urgent_keywords = ("outage", "down", "critical", "urgent", "security", "breach", "failed", "alert", "98%", "vip")
    score = 9 if any(k in text for k in urgent_keywords) else 3
    if event.force_call:
        score = max(score, urgency_threshold)
    should_call = event.force_call or score >= urgency_threshold

    if language == "hi-IN":
        briefing = f"नमस्ते, मैं आपका AI असिस्टेंट बोल रहा हूँ। {event.source} से एक ज़रूरी अपडेट है: {event.title}। क्या आप इसे कन्फर्म करना चाहेंगे या बाद में याद दिलाऊँ?"
        actions = ["ठीक है (Acknowledge)", "30 मिनट बाद याद दिलाएं", "आगे भेजें"]
    elif language == "hinglish":
        briefing = f"Hi, main aapka AI assistant bol raha hoon. {event.source} se ek urgent update hai: {event.title}. Kya aap isse acknowledge karna chahenge ya 30 minute baad remind karoon?"
        actions = ["Acknowledge", "30 min snooze", "Escalate"]
    else:
        briefing = (
            f"Hi, this is your AI assistant calling with an update from {event.source}. "
            f"{event.title}. {event.details[:180]}. Would you like to acknowledge this, snooze it, or escalate?"
        )
        actions = ["Acknowledge", "Snooze 30m", "Escalate"]

    return TriageResult(
        should_call=should_call,
        urgency_score=score,
        reason="Fallback keyword triage.",
        spoken_briefing=briefing,
        suggested_actions=actions,
    )


def _fallback_reply(user_message: str, language: str = "en-US") -> CallReplyDecision:
    lower = user_message.lower().strip()
    if any(word in lower for word in ("summary", "send", "note", "message")):
        return CallReplyDecision(
            agent_reply="Sure, I have sent the call summary to your phone.",
            resolved=True,
            decision="Summary Sent",
            action_type="send_summary",
            action_note=f"User requested summary: {user_message}",
        )
    if any(word in lower for word in ("ack", "ok", "got it", "approve", "yes", "1", "done", "bye", "haan", "theek", "ठीक")):
        msg = "ठीक है, मैंने इसे नोट कर लिया है। धन्यवाद!" if language == "hi-IN" else (
            "Theek hai, maine note kar liya hai. Thank you!" if language == "hinglish" else
            "Got it, I have logged your acknowledgment. Have a great day!"
        )
        return CallReplyDecision(
            agent_reply=msg,
            resolved=True,
            decision="Acknowledged",
            action_type="acknowledge",
        )
    if any(word in lower for word in ("snooze", "later", "remind", "2", "baad", "बाद", "minute")):
        msg = "ठीक है, मैं आपको 30 मिनट बाद दोबारा कॉल करूँगा।" if language == "hi-IN" else (
            "Okay, main aapko 30 minute baad call back karoonga." if language == "hinglish" else
            "Understood, I will snooze this and call you back in 30 minutes."
        )
        return CallReplyDecision(
            agent_reply=msg,
            resolved=True,
            decision="Snoozed 30m",
            action_type="snooze",
            snooze_minutes=30,
        )
    if any(word in lower for word in ("escalate", "team", "3")):
        return CallReplyDecision(
            agent_reply="Okay, escalating this alert now. Goodbye!",
            resolved=True,
            decision="Escalated",
            action_type="escalate",
            action_note="Escalated by user on call",
        )
    prompt_msg = "क्या आप इसे कन्फर्म करना चाहेंगे या 30 मिनट बाद याद दिलाऊँ?" if language == "hi-IN" else (
        "Kya aap isse acknowledge karna chahenge ya 30 minute baad remind karoon?" if language == "hinglish" else
        "I heard you. Would you like me to acknowledge this alert, snooze it, or escalate it?"
    )
    return CallReplyDecision(agent_reply=prompt_msg, resolved=False, decision=None)
