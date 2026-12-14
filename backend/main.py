import json
import os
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

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

with open("baseline.json", "r") as f:
    BASELINE_DATA = json.load(f)


def extract_voice_features(file_path: str):
    # Faster: 8kHz sample rate, max 10 seconds analyzed
    y, sr = librosa.load(file_path, sr=8000, duration=10.0)

    f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, hop_length=512)
    voiced_f0 = f0[(f0 > 65) & (f0 < 500)]

    if len(voiced_f0) < 2:
        return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}

    mean_pitch = float(np.mean(voiced_f0))
    periods = 1.0 / voiced_f0
    jitter = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods) * 100)

    rms = librosa.feature.rms(y=y)[0]
    voiced_rms = rms[rms > np.percentile(rms, 20)]
    shimmer = (
        float(np.mean(np.abs(np.diff(voiced_rms))) / np.mean(voiced_rms) * 100)
        if len(voiced_rms) > 1
        else 0.0
    )

    return {
        "pitch_hz": round(mean_pitch, 2),
        "jitter_pct": round(jitter, 2),
        "shimmer_pct": round(shimmer, 2),
    }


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

        prompt = f"""
        You are Eco de Salud, a calm voice-health screening assistant (not a doctor).
        User's 10-day baseline: {base}
        Today's voice check: {current}
        Triage level: {severity.upper()}
        Language: {language}

        Write a 2-sentence plain-language summary explaining what changed and what to do next in {language}.
        Always remind them this is a screening aid, not a medical diagnosis.
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )

        return {
            "severity": severity,
            "features": current,
            "baseline": base,
            "advice": response.text.strip(),
            "history": BASELINE_DATA["history"],
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)