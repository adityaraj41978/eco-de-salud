---
title: Eco de Salud
emoji: 🎙️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
---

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

## Setup & Run Locally

```bash
git clone [https://github.com/adityaraj41978/eco-de-salud.git](https://github.com/adityaraj41978/eco-de-salud.git)
cd eco-de-salud
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

- **Sign-In Page:** `http://127.0.0.1:8000/login.html`
- **Voice Check-Up App:** `http://127.0.0.1:8000/`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

---

## Privacy & Disclaimer

- **Privacy by design:** Uploaded or recorded audio is processed in temporary storage and deleted immediately after feature extraction; only numeric voice metrics are saved per user.
- **Screening aid only:** Eco de Salud is intended for vocal wellness tracking and screening awareness—it is **not** a medical diagnosis. Consult a qualified healthcare professional if hoarseness or vocal fatigue persists.