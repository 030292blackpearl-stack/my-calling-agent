from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_live_model: str = "gemini-2.5-flash-native-audio-preview-12-2025"

    user_phone_number: str = ""
    ntfy_topic: str = ""
    call_mode: Literal["ntfy_voice", "simulator", "twilio_interactive", "twilio_live"] = "ntfy_voice"
    urgency_threshold: int = 7

    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""

    public_base_url: str = "http://localhost:8000"
    database_path: str = "data/agent.db"


settings = Settings()
