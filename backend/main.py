import asyncio
import json
import os
import re
import tempfile
import librosa
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from google import genai

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASELINE_PATH = os.path.join(BASE_DIR, "baseline.json")

DEFAULT_BASELINE = {
    "baseline_avg": {"pitch_hz": 145.0, "jitter_pct": 0.42, "shimmer_pct": 2.1},
    "history": [
        {"day": "Day 1", "pitch_hz": 144.2, "jitter_pct": 0.40, "shimmer_pct": 2.05},
        {"day": "Day 2", "pitch_hz": 146.1, "jitter_pct": 0.43, "shimmer_pct": 2.12},
        {"day": "Day 3", "pitch_hz": 144.8, "jitter_pct": 0.42, "shimmer_pct": 2.13},
    ],
}

if os.path.exists(BASELINE_PATH):
    with open(BASELINE_PATH, "r") as f:
        BASELINE_DATA = json.load(f)
else:
    BASELINE_DATA = DEFAULT_BASELINE

FALLBACK_ADVICE = {
    "green": {
        "English": "Your voice biomarkers are close to your normal baseline today, with no signs of vocal strain. Keep staying hydrated and check in again tomorrow. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आज आपकी आवाज़ के संकेत आपके सामान्य स्तर के करीब हैं और किसी तनाव के लक्षण नहीं हैं। पानी पीते रहें और कल फिर जांच करें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "இன்று உங்கள் குரல் அளவுகள் உங்கள் வழக்கமான நிலைக்கு அருகில் உள்ளன, எந்த சோர்வும் தெரியவில்லை. நிறைய தண்ணீர் குடித்துவிட்டு நாளை மீண்டும் சரிபார்க்கவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
    },
    "amber": {
        "English": "Your voice shows mild changes in stability compared to your usual baseline. Rest your voice, drink warm fluids, and monitor how you feel over the next day. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आपकी आवाज़ की स्थिरता में सामान्य से हल्का बदलाव दिख रहा है। अपनी आवाज़ को आराम दें, गुनगुना पानी पिएं और अगले दिन तक ध्यान रखें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "உங்கள் வழக்கமான நிலையை விட இன்று குரலில் சிறிய மாற்றம் தெரிகிறது. குரலுக்கு ஓய்வு கொடுத்து, வெதுவெதுப்பான நீர் அருந்தி அடுத்த நாள் வரை கவனிக்கவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
    },
    "red": {
        "English": "Your voice shows noticeable strain and irregular stability compared to your baseline. Please rest your voice and consider consulting a healthcare professional if you feel unwell. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आपकी आवाज़ में सामान्य स्तर की तुलना में स्पष्ट तनाव और बदलाव दिख रहा है। कृपया आवाज़ को आराम दें और अस्वस्थ महसूस होने पर डॉक्टर से सलाह लें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "உங்கள் வழக்கமான நிலையை விட குரலில் அதிக சோர்வு மற்றும் மாற்றம் தெரிகிறது. தயவுசெய்து ஓய்வு எடுத்துக்கொண்டு, உடல்நிலை சரியில்லாமல் இருந்தால் மருத்துவரை அணுகவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
    },
}


def extract_voice_features(file_path: str):
    try:
        # Faster: 8kHz sample rate, max 10 seconds analyzed
        y, sr = librosa.load(file_path, sr=8000, duration=10.0)
        if len(y) < 1024 or float(np.max(np.abs(y))) < 1e-4:
            return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}

        f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, hop_length=512)
        voiced_f0 = f0[(f0 > 65) & (f0 < 500)]

        if len(voiced_f0) < 2:
            return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}

        mean_pitch = float(np.mean(voiced_f0))
        periods = 1.0 / voiced_f0
        mean_period = float(np.mean(periods))
        jitter = (
            float(np.mean(np.abs(np.diff(periods))) / mean_period * 100)
            if mean_period > 0
            else 0.0
        )

        rms = librosa.feature.rms(y=y)[0]
        voiced_rms = rms[rms > np.percentile(rms, 20)]
        mean_rms = float(np.mean(voiced_rms)) if len(voiced_rms) > 1 else 0.0
        shimmer = (
            float(np.mean(np.abs(np.diff(voiced_rms))) / mean_rms * 100)
            if mean_rms > 0
            else 0.0
        )

        return {
            "pitch_hz": round(mean_pitch, 2),
            "jitter_pct": round(jitter, 2),
            "shimmer_pct": round(shimmer, 2),
        }
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}


async def generate_advice(base: dict, current: dict, severity: str, language: str) -> str:
    fallback = FALLBACK_ADVICE.get(severity, FALLBACK_ADVICE["green"]).get(
        language, FALLBACK_ADVICE[severity]["English"]
    )

    if client is None:
        return fallback

    prompt = f"""
    You are Eco de Salud, a calm voice-health screening assistant (not a doctor).
    User's 10-day baseline: {base}
    Today's voice check: {current}
    Triage level: {severity.upper()}
    Language: {language}

    Write a 2-to-3 sentence plain-language summary explaining what changed and what to do next strictly in {language}.
    Rules:
    - Plain text only. Do NOT use Markdown, bullet points, asterisks, or emojis (this will be read aloud by text-to-speech).
    - Always remind them this is a screening aid, not a medical diagnosis.
    """

    try:
        response = await asyncio.wait_for(
            asyncio.to_thread(
                client.models.generate_content,
                model="gemini-3.5-flash-lite",
                contents=prompt,
            ),
            timeout=8.0,
        )
        text = (response.text or "").strip()
        # Strip any accidental Markdown symbols for clean TTS
        text = re.sub(r"[*_#`]", "", text)
        return text if text else fallback
    except Exception as e:
        print(f"Gemini fallback triggered ({e})")
        return fallback


@app.post("/analyze")
async def analyze_voice(
    audio: UploadFile = File(...),
    language: str = Form("English"),
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        current = extract_voice_features(tmp_path)
        base = BASELINE_DATA["baseline_avg"]

        jitter_diff = current["jitter_pct"] - base["jitter_pct"]
        shimmer_diff = current["shimmer_pct"] - base["shimmer_pct"]

        if jitter_diff > 0.6 or shimmer_diff > 2.5:
            severity = "red"
        elif jitter_diff > 0.25 or shimmer_diff > 1.0:
            severity = "amber"
        else:
            severity = "green"

        advice = await generate_advice(base, current, severity, language)

        return {
            "severity": severity,
            "features": current,
            "baseline": base,
            "advice": advice,
            "history": BASELINE_DATA["history"],
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)