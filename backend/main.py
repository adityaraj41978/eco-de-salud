import os

# Must be set before importing librosa/numba to stay within 512 MB RAM on free hosting
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import librosa
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None

try:
    from google import genai
except Exception:
    genai = None

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
USER_DATA_DIR = BASE_DIR / "user_data"
MODEL_PATH = BASE_DIR / "voice_model.joblib"

USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Eco de Salud API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_trained_model() -> Any:
    if not MODEL_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"Warning: could not load {MODEL_PATH}: {exc}")
        return None


VOICE_MODEL = load_trained_model()


class AdviceRequest(BaseModel):
    risk_level: str = "green"
    severity_score: float = 0.0
    pitch_hz: float = 0.0
    baseline_pitch_hz: float = 0.0
    jitter_pct: float = 0.0
    shimmer_pct: float = 0.0
    baseline_samples: int = 0
    baseline_ready: bool = False
    language: str = "en"


def sanitize_username(username: Optional[str]) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", (username or "guest").strip())
    return cleaned[:40] or "guest"


def get_user_file(username: str) -> Path:
    safe = sanitize_username(username)
    return USER_DATA_DIR / f"{safe}.json"


def load_user_state(username: str) -> Dict[str, Any]:
    path = get_user_file(username)
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("username", sanitize_username(username))
                data.setdefault("baseline_records", [])
                data.setdefault("baseline", {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0})
                data.setdefault("history", [])
                return data
        except Exception:
            pass
    return {
        "username": sanitize_username(username),
        "baseline_records": [],
        "baseline": {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0},
        "history": [],
    }


def save_user_state(username: str, state: Dict[str, Any]) -> None:
    USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = get_user_file(username)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp_path.replace(path)


def convert_to_clean_wav(input_path: str) -> Optional[str]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin and imageio_ffmpeg is not None:
        try:
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None
    if not ffmpeg_bin:
        return None

    out_fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        input_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        out_path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=20)
        return out_path
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        return None


def load_audio_mono_16k(file_path: str) -> tuple[np.ndarray, int]:
    try:
        y, sr = librosa.load(file_path, sr=16000, mono=True, duration=35.0)
        if y is not None and len(y) > 0:
            return y, sr
    except Exception:
        pass

    converted = convert_to_clean_wav(file_path)
    if converted:
        try:
            y, sr = librosa.load(converted, sr=16000, mono=True, duration=35.0)
            if y is not None and len(y) > 0:
                return y, sr
        finally:
            if os.path.exists(converted):
                os.remove(converted)

    raise ValueError("Unable to decode audio file. Please record again or upload a valid .wav file.")


def extract_acoustic_features(y: np.ndarray, sr: int, voice_profile: str) -> Dict[str, Any]:
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < int(0.35 * sr):
        raise ValueError("Audio is too short or silent. Please speak clearly for at least 3 seconds.")

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak

    profile = (voice_profile or "auto").strip().lower()
    if profile == "male":
        fmin, fmax = 65.0, 250.0
    elif profile == "female":
        fmin, fmax = 120.0, 450.0
    else:
        fmin, fmax = 65.0, 500.0

    hop_length = 256
    frame_length = 1024

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    f0 = librosa.yin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop_length)

    min_len = min(len(rms), len(f0))
    rms = rms[:min_len]
    f0 = f0[:min_len]

    rms_thresh = max(0.02, float(np.percentile(rms, 25)))
    voiced_mask = (
        np.isfinite(f0)
        & (rms >= rms_thresh)
        & (f0 > fmin * 1.03)
        & (f0 < fmax * 0.97)
    )

    voiced_f0 = f0[voiced_mask]
    voiced_rms = rms[voiced_mask]

    if len(voiced_f0) >= 4:
        pitch_hz = float(np.median(voiced_f0))
        pitch_std = float(np.std(voiced_f0))
        periods = 1.0 / np.maximum(voiced_f0, 1.0)
        jitter_pct = float(np.mean(np.abs(np.diff(periods))) / np.maximum(np.mean(periods), 1e-6) * 100.0)
        shimmer_pct = float(np.mean(np.abs(np.diff(voiced_rms))) / np.maximum(np.mean(voiced_rms), 1e-6) * 100.0)
    else:
        pitch_hz = float(np.median(f0[np.isfinite(f0)])) if np.any(np.isfinite(f0)) else 0.0
        pitch_std = 0.0
        jitter_pct = 0.65
        shimmer_pct = 2.8

    jitter_pct = float(np.clip(jitter_pct, 0.05, 15.0))
    shimmer_pct = float(np.clip(shimmer_pct, 0.2, 25.0))

    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop_length)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_length)

    feature_vec = [
        pitch_hz,
        pitch_std,
        jitter_pct,
        shimmer_pct,
        float(np.mean(rms)),
        float(np.std(rms)),
        float(np.mean(zcr)),
        float(np.std(zcr)),
        float(np.mean(centroid)),
        float(np.std(centroid)),
        float(np.mean(bandwidth)),
        float(np.std(bandwidth)),
        float(np.mean(rolloff)),
        float(np.mean(flatness)),
    ] + [float(m) for m in np.mean(mfccs, axis=1)]

    return {
        "pitch_hz": round(pitch_hz, 1),
        "jitter_pct": round(jitter_pct, 2),
        "shimmer_pct": round(shimmer_pct, 2),
        "feature_vector": np.array(feature_vec, dtype=np.float32),
    }


def score_vocal_strain(
    metrics: Dict[str, Any],
    baseline: Dict[str, float],
    baseline_ready: bool,
) -> tuple[float, str]:
    if not baseline_ready:
        return 0.0, "calibrating"

    base_pitch = max(float(baseline.get("pitch_hz") or metrics["pitch_hz"] or 120.0), 50.0)
    base_jitter = max(float(baseline.get("jitter_pct") or 0.6), 0.15)
    base_shimmer = max(float(baseline.get("shimmer_pct") or 2.5), 0.5)

    pitch_shift = abs(metrics["pitch_hz"] - base_pitch) / base_pitch
    jitter_rise = max(0.0, (metrics["jitter_pct"] - base_jitter) / base_jitter)
    shimmer_rise = max(0.0, (metrics["shimmer_pct"] - base_shimmer) / base_shimmer)

    deviation_score = min(
        100.0,
        (pitch_shift * 90.0) + (jitter_rise * 38.0) + (shimmer_rise * 32.0),
    )

    model_score = deviation_score
    if VOICE_MODEL is not None:
        try:
            vec = metrics["feature_vector"]
            expected = getattr(VOICE_MODEL, "n_features_in_", len(vec))
            if len(vec) < expected:
                vec = np.pad(vec, (0, expected - len(vec)))
            elif len(vec) > expected:
                vec = vec[:expected]
            X = vec.reshape(1, -1)
            if hasattr(VOICE_MODEL, "predict_proba"):
                probs = VOICE_MODEL.predict_proba(X)[0]
                model_score = float(probs[-1]) * 100.0
            else:
                pred = float(VOICE_MODEL.predict(X)[0])
                model_score = 72.0 if pred >= 1 else 18.0
        except Exception:
            model_score = deviation_score

    severity = round(min(100.0, max(0.0, 0.7 * deviation_score + 0.3 * model_score)), 1)

    if severity >= 65.0:
        risk = "red"
    elif severity >= 35.0:
        risk = "amber"
    else:
        risk = "green"

    return severity, risk


def build_fallback_advice(req: AdviceRequest) -> str:
    lang = (req.language or "en").lower()
    risk = (req.risk_level or "green").lower()

    if risk == "calibrating":
        day_num = min(max(req.baseline_samples, 1), 3)
        if lang == "hi":
            return (
                f"बेसलाइन कैलिब्रेशन (दिन {day_num}/3) रिकॉर्ड हो गया है।\n"
                "• अपनी सामान्य आवाज़ में प्रतिदिन एक बार जांच जारी रखें।\n"
                "• गुनगुना पानी पिएं और गले को आराम दें।"
            )
        if lang == "ta":
            return (
                f"அடிப்படை அளவீடு (நாள் {day_num}/3) பதிவு செய்யப்பட்டுள்ளது.\n"
                "• உங்கள் இயல்பான குரலில் தினமும் ஒருமுறை பரிசோதனையைத் தொடரவும்.\n"
                "• வெதுவெதுப்பான நீர் அருந்தி குரலுக்கு ஓய்வு கொடுங்கள்."
            )
        return (
            f"Baseline calibration Day {day_num}/3 saved.\n"
            "• Continue recording once daily in your natural speaking voice.\n"
            "• Stay hydrated with warm or room-temperature water."
        )

    if risk == "red":
        if lang == "hi":
            return (
                "आपकी आवाज़ में सामान्य बेसलाइन की तुलना में अधिक तनाव दिख रहा है।\n"
                "• आज बोलना कम करें और आवाज़ को पूरा आराम दें।\n"
                "• पर्याप्त पानी पिएं और तेज़ आवाज़ या फुसफुसाने से बचें।\n"
                "• यदि भारीपन 2–3 दिनों तक बना रहे, तो डॉक्टर से सलाह लें।"
            )
        if lang == "ta":
            return (
                "உங்கள் அடிப்படை அளவை விட குரல் சோர்வு அதிகமாக உள்ளது.\n"
                "• இன்று அதிகம் பேசுவதைத் தவிர்த்து குரலுக்கு முழு ஓய்வு கொடுங்கள்.\n"
                "• போதிய நீர் அருந்துங்கள்; சத்தமாகப் பேசுவதைத் தவிர்க்கவும்.\n"
                "• குரல் மாற்றம் 2–3 நாட்களுக்கு மேல் நீடித்தால் மருத்துவரை அணுகவும்."
            )
        return (
            "Noticeable vocal strain detected compared to your personal baseline.\n"
            "• Rest your voice today and avoid shouting or whispering.\n"
            "• Sip warm water frequently and avoid dry, dusty air.\n"
            "• Consult a healthcare professional if hoarseness persists beyond 2–3 days."
        )

    if risk == "amber":
        if lang == "hi":
            return (
                "आपकी आवाज़ में हल्का तनाव देखा गया है।\n"
                "• बीच-बीच में 15–20 मिनट आवाज़ को आराम दें।\n"
                "• गुनगुना पानी पिएं और कैफीन कम लें।"
            )
        if lang == "ta":
            return (
                "உங்கள் குரலில் லேசான சோர்வு தெரிகிறது.\n"
                "• இடையிடையே 15–20 நிமிடங்கள் குரலுக்கு ஓய்வு கொடுங்கள்.\n"
                "• வெதுவெதுப்பான நீர் அருந்துங்கள்."
            )
        return (
            "Mild vocal fatigue detected relative to your baseline.\n"
            "• Take short 15–20 minute voice breaks between speaking sessions.\n"
            "• Drink plenty of water and limit excess caffeine."
        )

    if lang == "hi":
        return (
            "आपकी आवाज़ के संकेत आपके व्यक्तिगत बेसलाइन के अनुरूप सामान्य हैं।\n"
            "• नियमित रूप से पानी पीते रहें और गले को हाइड्रेटेड रखें।"
        )
    if lang == "ta":
        return (
            "உங்கள் குரல் அளவீடுகள் உங்கள் இயல்பான நிலையில் சீராக உள்ளன.\n"
            "• தொடர்ந்து போதிய நீர் அருந்தி குரல் நலத்தைப் பாதுகாக்கவும்."
        )
    return (
        "Your vocal biomarkers are steady and aligned with your personal baseline.\n"
        "• Keep hydrating regularly and maintain comfortable speaking volume."
    )


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": VOICE_MODEL is not None,
        "frontend_ready": FRONTEND_DIR.exists(),
    }


@app.get("/baseline")
def get_baseline(username: str = Query("guest")) -> Dict[str, Any]:
    state = load_user_state(username)
    samples = len(state.get("baseline_records", []))
    ready = samples >= 3
    base = state.get("baseline", {})
    return {
        "username": state["username"],
        "baseline_pitch_hz": base.get("pitch_hz", 0.0),
        "baseline_jitter_pct": base.get("jitter_pct", 0.0),
        "baseline_shimmer_pct": base.get("shimmer_pct", 0.0),
        "baseline_samples": samples,
        "baseline_days_required": 3,
        "baseline_ready": ready,
        "history": state.get("history", [])[-30:],
    }


@app.post("/analyze")
async def analyze_voice(
    file: UploadFile = File(...),
    set_baseline: str = Form("false"),
    language: str = Form("en"),
    voice_profile: str = Form("auto"),
    username: str = Form("guest"),
) -> Dict[str, Any]:
    suffix = Path(file.filename or "voice.wav").suffix or ".wav"
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(tmp_fd)

    try:
        with open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)

        y, sr = load_audio_mono_16k(tmp_path)
        metrics = extract_acoustic_features(y, sr, voice_profile)

        state = load_user_state(username)
        force_baseline = str(set_baseline).strip().lower() in {"1", "true", "yes", "on"}
        records: List[Dict[str, float]] = state.get("baseline_records", [])

        if force_baseline or len(records) < 3:
            records.append(
                {
                    "pitch_hz": metrics["pitch_hz"],
                    "jitter_pct": metrics["jitter_pct"],
                    "shimmer_pct": metrics["shimmer_pct"],
                }
            )
            if len(records) > 3:
                records = records[-3:]
            state["baseline_records"] = records

        samples = len(records)
        baseline_ready = samples >= 3

        if samples > 0:
            baseline = {
                "pitch_hz": round(float(np.mean([r["pitch_hz"] for r in records])), 1),
                "jitter_pct": round(float(np.mean([r["jitter_pct"] for r in records])), 2),
                "shimmer_pct": round(float(np.mean([r["shimmer_pct"] for r in records])), 2),
            }
        else:
            baseline = {"pitch_hz": 0.0, "jitter_pct": 0.0, "shimmer_pct": 0.0}

        state["baseline"] = baseline
        severity_score, risk_level = score_vocal_strain(metrics, baseline, baseline_ready)

        now = datetime.utcnow()
        entry = {
            "date": now.strftime("%Y-%m-%d"),
            "timestamp": now.isoformat() + "Z",
            "pitch_hz": metrics["pitch_hz"],
            "jitter_pct": metrics["jitter_pct"],
            "shimmer_pct": metrics["shimmer_pct"],
            "severity_score": severity_score,
            "risk_level": risk_level,
        }
        history = state.get("history", [])
        history.append(entry)
        state["history"] = history[-30:]

        save_user_state(username, state)

        return {
            "username": state["username"],
            "pitch_hz": metrics["pitch_hz"],
            "jitter_pct": metrics["jitter_pct"],
            "shimmer_pct": metrics["shimmer_pct"],
            "severity_score": severity_score,
            "risk_level": risk_level,
            "baseline_pitch_hz": baseline["pitch_hz"],
            "baseline_jitter_pct": baseline["jitter_pct"],
            "baseline_shimmer_pct": baseline["shimmer_pct"],
            "baseline_samples": samples,
            "baseline_days_required": 3,
            "baseline_ready": baseline_ready,
            "history": state["history"],
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio processing error: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        gc.collect()


@app.post("/advice")
def generate_advice(req: AdviceRequest) -> Dict[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        return {"advice": build_fallback_advice(req)}

    lang_name = {"hi": "Hindi", "ta": "Tamil"}.get((req.language or "en").lower(), "English")
    prompt = (
        f"You are a concise, supportive vocal wellness assistant. Respond in {lang_name} "
        "in 3 short bullet points (under 65 words total, plain text without markdown bolding). "
        f"Status: {req.risk_level.upper()}, Severity: {req.severity_score}/100, "
        f"Pitch: {req.pitch_hz} Hz (Baseline: {req.baseline_pitch_hz} Hz), "
        f"Jitter: {req.jitter_pct}%, Shimmer: {req.shimmer_pct}%. "
        "Give practical hydration and voice-rest advice without diagnosing disease."
    )
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (response.text or "").strip()
        return {"advice": text if text else build_fallback_advice(req)}
    except Exception:
        return {"advice": build_fallback_advice(req)}


@app.post("/reset")
def reset_user_data(username: str = Query("guest")) -> Dict[str, Any]:
    safe_name = sanitize_username(username)
    target = get_user_file(safe_name)
    deleted = False
    if target.exists():
        target.unlink()
        deleted = True
    return {"status": "reset", "username": safe_name, "deleted": deleted}


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")