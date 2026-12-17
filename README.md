# AI Attention Caller Agent

An AI agent that monitors incoming updates/alerts, uses **Gemini** to decide whether your immediate attention is required, and places a **2-way conversational call** to your phone number.

## Architecture

1. **Triage Brain (`app/services/triage.py`)**: Uses `google-genai` (`gemini-2.5-flash`) to score incoming events (1–10) against your attention rules and generate a concise spoken briefing.
2. **2-Way Voice & Calling (`app/services/caller.py`, `app/services/audio.py`, `app/main.py`)**:
   - **Browser Simulator (`simulator`)**: Test 2-way voice/text calls immediately in the web dashboard using your browser's mic & speakers (no Twilio needed).
   - **Twilio + Gemini Live API (`twilio_live`)**: Real-time, full-duplex 2-way voice over a real phone call via Twilio Media Streams (`/ws/twilio-media/{call_id}`) bridged to Gemini Live API.
   - **Twilio Interactive (`twilio_interactive`)**: Turn-based 2-way phone call using Twilio `<Say>` + `<Gather input="speech">` + Gemini.
3. **Persistence (`app/services/store.py`)**: SQLite database (`data/agent.db`) storing your phone number, rules, events, call transcripts, and decisions.

## Quick Start (Test 2-Way Calls Right Now)

1. **Create your `.env` file**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set your `GEMINI_API_KEY` (and optionally `USER_PHONE_NUMBER`).

2. **Install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Run the server**:
   ```powershell
   uvicorn app.main:app --reload --port 8000
   ```
   Open `http://localhost:8000` in your browser to save your phone number, send test updates, and have a live 2-way conversation with the agent.

## Enabling Real Phone Calls (Twilio + Gemini Live)

1. Create a free/trial account at [twilio.com](https://www.twilio.com/), get a Twilio phone number, and verify your personal phone number.
2. Expose your local server with a tunnel (e.g., `ngrok http 8000` or `cloudflared tunnel --url http://localhost:8000`).
3. Update `.env`:
   - `CALL_MODE=twilio_live` (or `twilio_interactive`)
   - `USER_PHONE_NUMBER=+1...` (your phone number in E.164 format)
   - `TWILIO_ACCOUNT_SID=...`
   - `TWILIO_AUTH_TOKEN=...`
   - `TWILIO_FROM_NUMBER=+1...`
   - `PUBLIC_BASE_URL=https://your-tunnel-url`
4. Restart the server. Any urgent event sent to `POST /api/events` will now ring your phone with a 2-way Gemini voice conversation.
