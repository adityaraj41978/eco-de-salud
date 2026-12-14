# CONTEXT.md — Eco de Salud (Voice as a Vital Sign)

## 1. Project Overview
A mobile-first web app for an 8-hour hackathon. Users record a 30-second voice check ("Say aaah, then count 1 to 20"), which is sent to a FastAPI backend. The backend extracts vocal features (pitch, jitter, shimmer) using `librosa`, compares them against a pre-seeded baseline, and uses the Gemini API to return a Green/Amber/Red triage card and spoken advice in English, Hindi, or Tamil.
**Disclaimer:** Always display "Screening aid only, not a medical diagnosis."

## 2. Strict Rules for AI Assistants
- NEVER rename files, HTML IDs, CSS classes, or JSON keys listed below.
- ONLY edit the specific file requested by the user.
- Use Vanilla HTML, CSS, and JavaScript (no React, no Tailwind, no build tools).
- Load Chart.js via CDN in `index.html`.

## 3. Exact Folder Structure
eco-de-salud/
├── CONTEXT.md
├── backend/
│   ├── main.py          # FastAPI server, librosa extraction, Gemini API
│   ├── baseline.json    # Pre-seeded 10-day baseline & history
│   └── requirements.txt
└── frontend/
    ├── index.html       # Main layout & locked IDs
    ├── style.css        # Mobile-first styling & theme
    ├── mic.js           # Audio recording, API call, TTS playback
    └── chart.js         # Chart.js trend graph rendering

## 4. API Contract (Backend <-> Frontend)
- **Base URL:** `http://127.0.0.1:8000`
- **Endpoint:** `POST /analyze`
- **Request:** `multipart/form-data`
  - `audio`: audio file (`.wav` or `.webm`)
  - `language`: string (`"English"`, `"Hindi"`, or `"Tamil"`)

- **Response (200 OK — JSON):**
```json
{
  "severity": "green",
  "features": {
    "pitch_hz": 145.2,
    "jitter_pct": 0.48,
    "shimmer_pct": 2.9
  },
  "baseline": {
    "pitch_hz": 145.0,
    "jitter_pct": 0.45,
    "shimmer_pct": 2.8
  },
  "advice": "Your voice is steady and matches your normal baseline. Keep checking in weekly. This is a screening aid, not a medical diagnosis.",
  "history": [
    {"day": "Day -9", "pitch_hz": 144.2, "jitter_pct": 0.44, "shimmer_pct": 2.7, "status": "green"},
    {"day": "Yesterday", "pitch_hz": 145.5, "jitter_pct": 0.44, "shimmer_pct": 2.7, "status": "green"}
  ]
}