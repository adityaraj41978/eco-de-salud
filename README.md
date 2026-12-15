# Eco de Salud

**Echo of Health** — a 30-second voice biomarker screening web app that tracks vocal vital signs (**pitch**, **jitter**, and **shimmer**) against a personal 3-day baseline and delivers spoken, local-language wellness triage.

---

## Features

- **3-Day Personal Baseline Calibration:** Recordings from Days 1–3 automatically compute each user's personal baseline averages (`pitch_hz`, `jitter_pct`, `shimmer_pct`). Starting Day 4, vocal strain severity (`0–100`) and risk triage (`GREEN` / `AMBER` / `RED`) are scored against the user's own baseline rather than a generic population average.
- **Gender-Aware Pitch Tracking:** Select **Auto** (`65–500 Hz`), **Male** (`65–250 Hz`), or **Female** (`120–450 Hz`) to constrain `librosa.yin` pitch bounds and minimize octave errors.
- **Per-User Data Isolation:** Accounts signed in via `login.html` store isolated baselines and 30-day histories in `backend/user_data/<username>.json`.
- **30-Day Trend Visualization:** Interactive Chart.js dashboard tracking day-wise pitch, jitter, shimmer, and severity trends.
- **Accessible & Multilingual Interface:** Supports **English**, **Hindi**, and **Tamil** with Web Speech API read-aloud, Light/Dark themes, and a one-tap **A+ Larger Text** toggle.
- **Fast Non-Blocking Analysis:** Cached ML model loading, live microphone waveform visualizer, `.wav` upload fallback for noisy environments, and asynchronous Gemini API wellness advice with timeout and offline fallback.

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, `librosa`, `scikit-learn` (ExtraTrees classifier), `joblib`, `google-genai`
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Chart.js, Web Audio API, Web Speech API

---

## Project Structure

```text
eco-de-salud/
├── backend/
│   ├── main.py                # FastAPI server, 34-feature extraction, personal baseline & triage API
│   ├── voice_model.joblib     # Trained ExtraTrees voice-strain classifier
│   └── user_data/             # Auto-created per-user JSON histories (gitignored)
├── frontend/
│   ├── login.html             # User sign-in & preferences page
│   ├── index.html             # 30-second voice check-up interface
│   ├── mic.js                 # Recording, WAV conversion, API integration & TTS playback
│   ├── chart.js               # 30-day biomarker trend chart
│   └── style.css              # Light/Dark themes & accessibility styles
├── train_from_raw.py          # Model training script
├── sample_test.wav            # Sample audio file for upload testing
├── start.sh                   # Quick startup script
└── requirements.txt           # Python dependencies
```

---

## Setup & Run Locally

### 1. Clone the repository
```bash
git clone [https://github.com/adityaraj41978/eco-de-salud.git](https://github.com/adityaraj41978/eco-de-salud.git)
cd eco-de-salud
```

### 2. Create a virtual environment and install dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. (Optional) Configure Gemini API key for AI wellness advice
Without an API key, the app automatically uses built-in local fallback guidance.
```bash
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Start the server
```bash
uvicorn backend.main:app --reload
```

### 5. Open the app
- **Sign-In Page:** `http://127.0.0.1:8000/login.html`
- **Voice Check-Up App:** `http://127.0.0.1:8000/`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check server, model, and frontend status |
| `GET` | `/baseline?username=<name>` | Retrieve a user's personal baseline and 30-day history |
| `POST` | `/analyze` | Extract 34 vocal features, update calibration/baseline, and return risk & severity |
| `POST` | `/advice` | Generate localized wellness guidance based on current metrics and personal baseline |

---

## Privacy & Disclaimer

- **Privacy by design:** Uploaded or recorded audio is processed in temporary storage and deleted immediately after feature extraction; only numeric voice metrics are saved per user.
- **Screening aid only:** Eco de Salud is intended for vocal wellness tracking and screening awareness—it is **not** a medical diagnosis. Consult a qualified healthcare professional if hoarseness or vocal fatigue persists.