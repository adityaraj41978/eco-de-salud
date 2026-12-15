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
    "baseline_avg": {"pitch_hz": 145.0, "jitter_pct": 0.45, "shimmer_pct": 2.8},
    "history": [
        {"day": "Day -3", "pitch_hz": 144.8, "jitter_pct": 0.47, "shimmer_pct": 2.8, "status": "green"},
        {"day": "Day -2", "pitch_hz": 145.2, "jitter_pct": 0.45, "shimmer_pct": 2.8, "status": "green"},
        {"day": "Yesterday", "pitch_hz": 145.5, "jitter_pct": 0.44, "shimmer_pct": 2.7, "status": "green"},
    ],
}

if os.path.exists(BASELINE_PATH):
    with open(BASELINE_PATH, "r") as f:
        BASELINE_DATA = json.load(f)
else:
    BASELINE_DATA = DEFAULT_BASELINE

LOW_QUALITY_ADVICE = {
    "English": "The recording had too much background noise or was too quiet to read clearly. Please move to a quieter spot, hold the phone closer, and try again. This is a wellness screening aid, not a medical diagnosis.",
    "Hindi": "रिकॉर्डिंग में पीछे का शोर ज़्यादा था या आवाज़ बहुत धीमी थी। कृपया शांत जगह पर जाएं, फोन को पास रखें और फिर से रिकॉर्ड करें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
    "Tamil": "பதிவில் பின்னணி சத்தம் அதிகமாக உள்ளது அல்லது குரல் மிகவும் மெதுவாக உள்ளது. தயவுசெய்து அமைதியான இடத்திற்குச் சென்று, போனை அருகில் வைத்து மீண்டும் பதிவு செய்யவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
    "Telugu": "రికార్డింగ్‌లో బ్యాక్‌గ్రౌండ్ శబ్దం ఎక్కువగా ఉంది లేదా గొంతు చాలా తక్కువగా ఉంది. దయచేసి నిశ్శబ్ద ప్రదేశానికి వెళ్లి, ఫోన్‌ను దగ్గరగా పట్టుకుని మళ్లీ ప్రయత్నించండి. ఇది ఆరోగ్య స్క్రీనింగ్ సహాయం మాత్రమే, వైద్య నిర్ధారణ కాదు.",
}

FALLBACK_ADVICE = {
    "green": {
        "English": "Your voice biomarkers are steady and close to your personal 30-day baseline today. No clinic visit is needed right now; keep staying hydrated and check in again tomorrow. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आज आपकी आवाज़ के संकेत आपके 30-दिन के सामान्य स्तर के करीब और स्थिर हैं। अभी डॉक्टर के पास जाने की ज़रूरत नहीं है, पानी पीते रहें और कल फिर जांच करें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "இன்று உங்கள் குரல் அளவுகள் உங்கள் வழக்கமான 30-நாள் நிலைக்கு அருகில் சீராக உள்ளன. இப்போது மருத்துவரை அணுகத் தேவையில்லை; நிறைய தண்ணீர் குடித்துவிட்டு நாளை மீண்டும் சரிபார்க்கவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
        "Telugu": "ఈరోజు మీ గొంతు సంకేతాలు మీ 30-రోజుల వ్యక్తిగత బేస్‌లైన్‌కు దగ్గరగా మరియు స్థిరంగా ఉన్నాయి. ఇప్పుడు డాక్టర్‌ను కలవాల్సిన అవసరం లేదు; నీరు బాగా తాగి రేపు మళ్లీ పరీక్షించండి. ఇది ఆరోగ్య స్క్రీనింగ్ సహాయం మాత్రమే, వైద్య నిర్ధారణ కాదు.",
    },
    "amber": {
        "English": "Your voice shows mild changes in stability compared to your personal 30-day baseline. Rest your voice, drink warm fluids, and re-check in 24 hours before deciding on a clinic visit. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आपकी आवाज़ की स्थिरता में आपके 30-दिन के सामान्य स्तर से हल्का बदलाव दिख रहा है। अपनी आवाज़ को आराम दें, गुनगुना पानी पिएं और 24 घंटे में फिर से जांच करें। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "உங்கள் 30-நாள் வழக்கமான நிலையை விட இன்று குரலில் சிறிய மாற்றம் தெரிகிறது. குரலுக்கு ஓய்வு கொடுத்து, வெதுவெதுப்பான நீர் அருந்தி 24 மணி நேரத்தில் மீண்டும் சரிபார்க்கவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
        "Telugu": "మీ 30-రోజుల వ్యక్తిగత బేస్‌లైన్‌తో పోలిస్తే మీ గొంతులో స్వల్ప మార్పు కనిపిస్తోంది. గొంతుకు విశ్రాంతి ఇచ్చి, గోరువెచ్చని నీరు తాగి 24 గంటల్లో మళ్లీ పరీక్షించండి. ఇది ఆరోగ్య స్క్రీనింగ్ సహాయం మాత్రమే, వైద్య నిర్ధారణ కాదు.",
    },
    "red": {
        "English": "Your voice shows noticeable strain and irregular stability compared to your personal 30-day baseline. Please rest your voice and schedule a visit with a doctor or clinic soon. This is a wellness screening aid, not a medical diagnosis.",
        "Hindi": "आपकी आवाज़ में आपके 30-दिन के सामान्य स्तर की तुलना में स्पष्ट तनाव और बदलाव दिख रहा है। कृपया आवाज़ को आराम दें और जल्द ही डॉक्टर या क्लिनिक में जांच कराएं। यह केवल एक स्वास्थ्य जांच सहायक है, चिकित्सकीय निदान नहीं।",
        "Tamil": "உங்கள் 30-நாள் வழக்கமான நிலையை விட குரலில் அதிக சோர்வு மற்றும் மாற்றம் தெரிகிறது. தயவுசெய்து குரலுக்கு ஓய்வு கொடுத்து, விரைவில் மருத்துவர் அல்லது மருத்துவமனையை அணுகவும். இது ஒரு ஆரோக்கிய பரிசோதனை உதவி மட்டுமே, மருத்துவ நோய் கண்டறிதல் அல்ல.",
        "Telugu": "మీ 30-రోజుల వ్యక్తిగత బేస్‌లైన్‌తో పోలిస్తే మీ గొంతులో స్పష్టమైన ఒత్తిడి మరియు మార్పు కనిపిస్తోంది. దయచేసి గొంతుకు విశ్రాంతి ఇచ్చి త్వరలో డాక్టర్ లేదా క్లినిక్‌ను సంప్రదించండి. ఇది ఆరోగ్య స్క్రీనింగ్ సహాయం మాత్రమే, వైద్య నిర్ధారణ కాదు.",
    },
}


def extract_voice_features(file_path: str):
    try:
        y, sr = librosa.load(file_path, sr=8000, duration=10.0)
        if len(y) < 1024 or float(np.max(np.abs(y))) < 1e-4:
            return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}, True

        rms = librosa.feature.rms(y=y)[0]
        noise_floor = float(np.percentile(rms, 20)) + 1e-6
        speech_peak = float(np.percentile(rms, 90))
        snr_ratio = speech_peak / noise_floor

        f0 = librosa.yin(y, fmin=65, fmax=500, sr=sr, hop_length=512)
        voiced_f0 = f0[(f0 > 65) & (f0 < 500)]

        if len(voiced_f0) < 2 or snr_ratio < 1.8:
            return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}, True

        mean_pitch = float(np.mean(voiced_f0))
        periods = 1.0 / voiced_f0
        mean_period = float(np.mean(periods))
        jitter = (
            float(np.mean(np.abs(np.diff(periods))) / mean_period * 100)
            if mean_period > 0
            else 0.0
        )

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
        }, False
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}, True


async def generate_advice(
    base: dict,
    current: dict,
    jitter_diff: float,
    shimmer_diff: float,
    severity: str,
    language: str,
) -> str:
    fallback = FALLBACK_ADVICE.get(severity, FALLBACK_ADVICE["green"]).get(
        language, FALLBACK_ADVICE[severity]["English"]
    )

    if client is None:
        return fallback

    next_step_rule = {
        "green": "Tell them no clinic visit is needed right now and to check in again tomorrow.",
        "amber": "Tell them to rest their voice, drink warm fluids, and re-check in 24 hours.",
        "red": "Tell them to rest their voice and schedule a doctor or clinic visit soon.",
    }.get(severity, "")

    prompt = f"""
    You are Eco de Salud, a calm community health-screening assistant (not a doctor).
    User's personal 30-day baseline: {base}
    Today's voice check: {current}
    Personal drift from baseline: jitter_diff={jitter_diff:+.2f}%, shimmer_diff={shimmer_diff:+.2f}%
    Triage level: {severity.upper()}
    Language: {language}

    Write a 2-to-3 sentence plain-language summary strictly in {language} explaining:
    1. Whether their voice changed compared to their personal 30-day baseline and how serious it is.
    2. What to do next: {next_step_rule}
    3. A brief reminder that this is a screening aid, not a medical diagnosis.

    Rules:
    - Plain text only. Do NOT use Markdown, bullet points, asterisks, or emojis (this will be read aloud by text-to-speech).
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
        current, low_quality = extract_voice_features(tmp_path)
        base = BASELINE_DATA["baseline_avg"]

        if low_quality:
            severity = "amber"
            advice = LOW_QUALITY_ADVICE.get(language, LOW_QUALITY_ADVICE["English"])
            updated_history = BASELINE_DATA["history"]
        else:
            jitter_diff = current["jitter_pct"] - base["jitter_pct"]
            shimmer_diff = current["shimmer_pct"] - base["shimmer_pct"]

            if jitter_diff > 0.6 or shimmer_diff > 2.5:
                severity = "red"
            elif jitter_diff > 0.25 or shimmer_diff > 1.0:
                severity = "amber"
            else:
                severity = "green"

            advice = await generate_advice(
                base, current, jitter_diff, shimmer_diff, severity, language
            )
            updated_history = BASELINE_DATA["history"] + [
                {
                    "day": "Today",
                    "pitch_hz": current["pitch_hz"],
                    "jitter_pct": current["jitter_pct"],
                    "shimmer_pct": current["shimmer_pct"],
                    "status": severity,
                }
            ]

        return {
            "severity": severity,
            "features": current,
            "baseline": base,
            "advice": advice,
            "history": updated_history,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)