import json
import os
import shutil
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import librosa
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "voice_model.joblib")
BASELINE_PATH = os.path.join(BASE_DIR, "baseline.json")

app = FastAPI(title="Eco de Salud API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AdviceRequest(BaseModel):
    risk_level: str
    severity_score: float
    pitch_hz: float
    jitter_pct: float
    shimmer_pct: float
    baseline_pitch_hz: Optional[float] = None
    language: str = "en"


def load_model_bundle() -> Optional[Dict[str, Any]]:
    if not os.path.exists(MODEL_PATH):
        return None
    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, dict) and "pipeline" in loaded and "feature_cols" in loaded:
        return loaded
    return {"pipeline": loaded, "feature_cols": ["pitch_hz", "jitter_pct", "shimmer_pct"]}


MODEL_BUNDLE = load_model_bundle()


def load_baseline() -> Dict[str, Any]:
    if not os.path.exists(BASELINE_PATH):
        return {
            "user_id": "default_user",
            "baseline_avg": None,
            "history": [],
        }
    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {"user_id": "default_user", "baseline_avg": None, "history": []}
    if not isinstance(data.get("history"), list):
        data["history"] = []
    if "baseline_avg" not in data:
        data["baseline_avg"] = None
    return data


def save_baseline(data: Dict[str, Any]) -> None:
    with open(BASELINE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def extract_voice_features_from_array(y: np.ndarray, sr: int) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.float32).flatten()
    if len(y) < 1024 or float(np.max(np.abs(y))) < 1e-6:
        raise ValueError("Audio clip is too quiet or too short for analysis.")

    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < 1024:
        y_trimmed = y

    peak = float(np.max(np.abs(y_trimmed)))
    if peak < 1e-6:
        raise ValueError("Audio signal has near-zero amplitude.")
    y_norm = y_trimmed / peak

    rms = librosa.feature.rms(y=y_norm)[0]
    f0 = librosa.yin(y_norm, fmin=65, fmax=500, sr=sr, hop_length=512)
    voiced_f0 = f0[(f0 > 65) & (f0 < 500)]

    if len(voiced_f0) < 2:
        raise ValueError("No clear voiced pitch detected. Speak or sustain 'aaa' clearly.")

    mean_pitch = float(np.mean(voiced_f0))
    std_pitch = float(np.std(voiced_f0))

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

    centroid = librosa.feature.spectral_centroid(y=y_norm, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_norm, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y_norm)[0]
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=13)

    feats: Dict[str, float] = {
        "pitch_hz": round(mean_pitch, 2),
        "pitch_std": round(std_pitch, 2),
        "jitter_pct": round(jitter, 2),
        "shimmer_pct": round(shimmer, 2),
        "centroid_mean": round(float(np.mean(centroid)), 2),
        "centroid_std": round(float(np.std(centroid)), 2),
        "bandwidth_mean": round(float(np.mean(bandwidth)), 2),
        "zcr_mean": round(float(np.mean(zcr)), 5),
    }

    for i in range(mfcc.shape[0]):
        feats[f"mfcc_{i+1}_mean"] = round(float(np.mean(mfcc[i])), 4)
        feats[f"mfcc_{i+1}_std"] = round(float(np.std(mfcc[i])), 4)

    return feats


def extract_voice_features(file_path: str) -> Dict[str, float]:
    y, sr = librosa.load(file_path, sr=8000, duration=10.0)
    return extract_voice_features_from_array(y, int(sr))


def compute_heuristic_severity(features: Dict[str, float], baseline_pitch: Optional[float]) -> float:
    jitter_val = float(features.get("jitter_pct", 0.0) or 0.0)
    shimmer_val = float(features.get("shimmer_pct", 0.0) or 0.0)
    pitch_val = float(features.get("pitch_hz", 0.0) or 0.0)

    jitter_score = min(max((jitter_val - 1.0) / 3.0, 0.0), 1.0)
    shimmer_score = min(max((shimmer_val - 3.0) / 8.0, 0.0), 1.0)

    if isinstance(baseline_pitch, (int, float)) and baseline_pitch > 0:
        pitch_shift = abs(pitch_val - float(baseline_pitch)) / float(baseline_pitch)
        pitch_score = min(max(pitch_shift / 0.25, 0.0), 1.0)
    else:
        pitch_score = 0.0

    raw = 0.4 * jitter_score + 0.4 * shimmer_score + 0.2 * pitch_score
    return round(min(max(raw * 100.0, 5.0), 95.0), 1)


def compute_hybrid_severity(features: Dict[str, float], baseline_pitch: Optional[float]) -> float:
    heuristic = compute_heuristic_severity(features, baseline_pitch)

    if MODEL_BUNDLE is None:
        return heuristic

    pipeline = MODEL_BUNDLE["pipeline"]
    feature_cols: List[str] = MODEL_BUNDLE["feature_cols"]
    row = {col: float(features.get(col, 0.0) or 0.0) for col in feature_cols}
    X = pd.DataFrame([row], columns=feature_cols)

    if hasattr(pipeline, "predict_proba"):
        ml_prob = float(pipeline.predict_proba(X)[0][1]) * 100.0
    else:
        ml_prob = float(pipeline.predict(X)[0]) * 100.0

    blended = 0.65 * ml_prob + 0.35 * heuristic
    return round(min(max(blended, 0.0), 100.0), 1)


def classify_risk(severity_score: float) -> str:
    if severity_score < 35.0:
        return "green"
    if severity_score < 65.0:
        return "amber"
    return "red"


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": MODEL_BUNDLE is not None,
        "feature_count": len(MODEL_BUNDLE["feature_cols"]) if MODEL_BUNDLE else 0,
    }


@app.get("/baseline")
def get_baseline() -> Dict[str, Any]:
    return load_baseline()


@app.post("/analyze")
async def analyze_voice(
    file: UploadFile = File(...),
    language: str = Form("en"),
    set_baseline: bool = Form(False),
) -> Dict[str, Any]:
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        features = extract_voice_features(tmp_path)
        baseline_data = load_baseline()
        history: List[Dict[str, Any]] = baseline_data["history"]

        raw_base = baseline_data.get("baseline_avg")
        base_pitch: Optional[float] = float(raw_base) if isinstance(raw_base, (int, float)) else None

        severity = compute_hybrid_severity(features, base_pitch)
        risk_level = classify_risk(severity)

        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "pitch_hz": features["pitch_hz"],
            "jitter_pct": features["jitter_pct"],
            "shimmer_pct": features["shimmer_pct"],
            "severity_score": severity,
            "risk_level": risk_level,
        }
        history.append(entry)
        history = history[-30:]

        if set_baseline or base_pitch is None:
            cal_samples = history[:3]
            baseline_data["baseline_avg"] = round(
                float(np.mean([float(item["pitch_hz"]) for item in cal_samples])), 2
            )

        baseline_data["history"] = history
        save_baseline(baseline_data)

        return {
            "pitch_hz": features["pitch_hz"],
            "pitch_std": features["pitch_std"],
            "jitter_pct": features["jitter_pct"],
            "shimmer_pct": features["shimmer_pct"],
            "severity_score": severity,
            "risk_level": risk_level,
            "baseline_pitch_hz": baseline_data.get("baseline_avg"),
            "history": history,
            "language": language,
            "features": features,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/advice")
def generate_advice(req: AdviceRequest) -> Dict[str, str]:
    fallback = (
        "Your voice check shows elevated strain indicators. Rest your voice, stay hydrated, "
        "avoid shouting or throat clearing, and re-check later. Consult a doctor if hoarseness "
        "or vocal fatigue persists for more than a few days."
        if req.language.lower().startswith("en")
        else "आपकी आवाज़ की जांच में तनाव के संकेत दिखे हैं। आवाज़ को आराम दें, पर्याप्त पानी पिएं, "
        "ज़ोर से बोलने या गला साफ़ करने से बचें और बाद में दोबारा जांच करें। यदि आवाज़ में भारीपन या "
        "थकान कुछ दिनों से अधिक रहे तो डॉक्टर से संपर्क करें।"
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"advice": fallback}

    try:
        client = genai.Client(api_key=api_key)
        lang_instruction = (
            "Respond in Hindi." if req.language.lower().startswith("hi") else "Respond in English."
        )
        prompt = (
            f"You are a voice-biomarker wellness assistant. {lang_instruction} "
            f"Give concise, practical non-diagnostic guidance based on: "
            f"risk_level={req.risk_level}, severity_score={req.severity_score}, "
            f"pitch_hz={req.pitch_hz}, baseline_pitch_hz={req.baseline_pitch_hz}, "
            f"jitter_pct={req.jitter_pct}, shimmer_pct={req.shimmer_pct}. "
            f"Include a clear note that this is screening/wellness information, not a medical diagnosis."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (getattr(response, "text", None) or "").strip()
        return {"advice": text or fallback}
    except Exception as exc:
        print(f"[WARN] Gemini /advice fallback triggered: {exc}")
        return {"advice": fallback}