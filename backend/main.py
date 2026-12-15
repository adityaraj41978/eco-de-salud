import json
import os
import re
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import librosa
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
MODEL_PATH = BASE_DIR / "voice_model.joblib"
USER_DATA_DIR = BASE_DIR / "user_data"
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
MAX_HISTORY = 30
BASELINE_DAYS_REQUIRED = 3

_MODEL_CACHE: Optional[Dict[str, Any]] = None

app = FastAPI(title="Eco de Salud API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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


def _sanitize_username(username: Optional[str]) -> str:
    cleaned = (username or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", cleaned).strip("_")
    return cleaned or "guest"


def _get_user_baseline_path(username: Optional[str]) -> Path:
    safe_user = _sanitize_username(username)
    return USER_DATA_DIR / f"{safe_user}.json"


def _find_estimator(obj: Any) -> Any:
    if hasattr(obj, "predict_proba") or hasattr(obj, "predict"):
        return obj
    if isinstance(obj, dict):
        for key in ("model", "estimator", "clf", "classifier", "pipeline"):
            val = obj.get(key)
            if hasattr(val, "predict_proba") or hasattr(val, "predict"):
                return val
        for val in obj.values():
            if hasattr(val, "predict_proba") or hasattr(val, "predict"):
                return val
    raise ValueError("Could not find a trained estimator with predict/predict_proba in voice_model.joblib.")


def _find_scaler(bundle: Any) -> Any:
    if not isinstance(bundle, dict):
        return None
    for key in ("scaler", "standard_scaler", "feature_scaler"):
        val = bundle.get(key)
        if val is not None and hasattr(val, "transform"):
            return val
    return None


def load_model_bundle() -> Dict[str, Any]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found at {MODEL_PATH}")
    raw = joblib.load(MODEL_PATH)
    _MODEL_CACHE = {
        "model": _find_estimator(raw),
        "scaler": _find_scaler(raw),
        "feature_names": raw.get("feature_names", []) if isinstance(raw, dict) else [],
    }
    return _MODEL_CACHE


def load_baseline(username: Optional[str] = "guest") -> Dict[str, Any]:
    safe_user = _sanitize_username(username)
    path = _get_user_baseline_path(safe_user)
    default_state: Dict[str, Any] = {
        "username": safe_user,
        "baseline_pitch_hz": None,
        "baseline_jitter_pct": None,
        "baseline_shimmer_pct": None,
        "baseline_samples": 0,
        "baseline_ready": False,
        "history": [],
    }
    if not path.exists():
        return default_state
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_state
        for k, v in default_state.items():
            data.setdefault(k, v)
        data["username"] = safe_user
        data["baseline_ready"] = int(data.get("baseline_samples", 0)) >= BASELINE_DAYS_REQUIRED
        return data
    except Exception:
        return default_state


def save_baseline(state: Dict[str, Any], username: Optional[str] = "guest") -> None:
    safe_user = _sanitize_username(username)
    path = _get_user_baseline_path(safe_user)
    state["username"] = safe_user
    state["history"] = list(state.get("history", []))[-MAX_HISTORY:]
    state["baseline_ready"] = int(state.get("baseline_samples", 0)) >= BASELINE_DAYS_REQUIRED
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _update_running_average(prev_val: Optional[float], prev_count: int, new_val: float) -> float:
    if prev_val is not None and prev_count > 0:
        return round(float(((prev_val * prev_count) + new_val) / (prev_count + 1)), 2)
    return round(float(new_val), 2)


def extract_34_features(audio_path: str, voice_profile: str = "auto") -> tuple[np.ndarray, Dict[str, float]]:
    y, sr = librosa.load(audio_path, sr=16000, mono=True, duration=15.0)
    if y is None or len(y) == 0:
        raise ValueError("Uploaded audio contains no usable samples.")

    trimmed, _ = librosa.effects.trim(y, top_db=25)
    signal = trimmed if len(trimmed) > int(0.2 * sr) else y

    profile = (voice_profile or "auto").strip().lower()
    if profile == "male":
        fmin, fmax = 65, 250
    elif profile == "female":
        fmin, fmax = 120, 450
    else:
        fmin, fmax = 65, 500

    f0 = librosa.yin(signal, fmin=fmin, fmax=fmax, sr=sr)
    voiced_f0 = f0[(f0 > fmin) & (f0 < fmax) & np.isfinite(f0)]
    pitch_hz = float(np.median(voiced_f0)) if len(voiced_f0) > 0 else 0.0

    if len(voiced_f0) > 2:
        diffs = np.abs(np.diff(voiced_f0))
        jitter_pct = float(np.clip((np.mean(diffs) / max(pitch_hz, 1.0)) * 100.0, 0.0, 25.0))
    else:
        jitter_pct = 0.0

    frame_len = max(int(0.025 * sr), 64)
    hop_len = max(int(0.010 * sr), 32)
    rms = librosa.feature.rms(y=signal, frame_length=frame_len, hop_length=hop_len)[0]
    voiced_rms = rms[rms > 1e-5]
    if len(voiced_rms) > 2:
        amp_diffs = np.abs(np.diff(voiced_rms))
        shimmer_pct = float(
            np.clip((np.mean(amp_diffs) / max(float(np.mean(voiced_rms)), 1e-5)) * 100.0, 0.0, 40.0)
        )
    else:
        shimmer_pct = 0.0

    zcr = float(
        np.mean(librosa.feature.zero_crossing_rate(y=signal, frame_length=frame_len, hop_length=hop_len))
    )
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=signal, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=signal, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=signal)))
    hnr_proxy = float(np.clip(1.0 - flatness, 0.0, 1.0))

    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    features = np.array(
        [
            pitch_hz,
            jitter_pct,
            shimmer_pct,
            zcr,
            centroid,
            bandwidth,
            rolloff,
            flatness,
            hnr_proxy,
            *mfcc_means.tolist(),
            *mfcc_stds.tolist(),
        ],
        dtype=np.float64,
    )
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    metrics = {
        "pitch_hz": round(pitch_hz, 2),
        "jitter_pct": round(jitter_pct, 2),
        "shimmer_pct": round(shimmer_pct, 2),
    }
    return features.reshape(1, -1), metrics


def _align_features_to_estimator(X: np.ndarray, estimator: Any) -> np.ndarray:
    expected = getattr(estimator, "n_features_in_", None)
    if isinstance(expected, (int, np.integer)) and expected > 0 and X.shape[1] != int(expected):
        expected_int = int(expected)
        if X.shape[1] > expected_int:
            return X[:, :expected_int]
        padded = np.zeros((X.shape[0], expected_int), dtype=X.dtype)
        padded[:, : X.shape[1]] = X
        return padded
    return X


def compute_risk_and_severity(
    model_bundle: Dict[str, Any],
    X: np.ndarray,
    metrics: Dict[str, float],
    state: Dict[str, Any],
) -> tuple[str, float]:
    model = model_bundle["model"]
    scaler = model_bundle.get("scaler")

    X_in = X
    if scaler is not None:
        X_scaled_ready = _align_features_to_estimator(X_in, scaler)
        X_in = scaler.transform(X_scaled_ready)

    X_model_ready = _align_features_to_estimator(X_in, model)

    strain_prob = 0.5
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_model_ready)[0]
        strain_prob = float(probs[1]) if len(probs) >= 2 else float(probs[0])
    else:
        pred = int(model.predict(X_model_ready)[0])
        strain_prob = 0.8 if pred == 1 else 0.2

    base_pitch = state.get("baseline_pitch_hz") or 0.0
    base_jitter = state.get("baseline_jitter_pct") or 0.0
    base_shimmer = state.get("baseline_shimmer_pct") or 0.0

    jitter_delta = max(0.0, metrics["jitter_pct"] - base_jitter)
    jitter_rel = jitter_delta / max(base_jitter, 0.5)
    jitter_term = min(jitter_rel * 20.0, 30.0)

    shimmer_delta = max(0.0, metrics["shimmer_pct"] - base_shimmer)
    shimmer_rel = shimmer_delta / max(base_shimmer, 1.0)
    shimmer_term = min(shimmer_rel * 20.0, 25.0)

    pitch_shift_term = 0.0
    if base_pitch > 0 and metrics["pitch_hz"] > 0:
        rel_shift = abs(metrics["pitch_hz"] - base_pitch) / base_pitch
        pitch_shift_term = min(rel_shift * 60.0, 15.0)

    model_term = strain_prob * 30.0

    severity = round(
        float(np.clip(model_term + jitter_term + shimmer_term + pitch_shift_term, 0.0, 100.0)), 1
    )

    if severity >= 65.0:
        risk = "red"
    elif severity >= 35.0:
        risk = "amber"
    else:
        risk = "green"

    return risk, severity


@app.get("/health")
def health_check() -> Dict[str, Any]:
    exists = MODEL_PATH.exists()
    return {
        "status": "ok",
        "model_present": exists,
        "frontend_present": (FRONTEND_DIR / "index.html").exists(),
    }


@app.get("/baseline")
def get_baseline(username: str = Query("guest")) -> Dict[str, Any]:
    return load_baseline(username)


@app.post("/analyze")
async def analyze_voice(
    file: UploadFile = File(...),
    set_baseline: bool = Form(False),
    language: str = Form("en"),
    voice_profile: str = Form("auto"),
    username: str = Form("guest"),
) -> Dict[str, Any]:
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        bundle = load_model_bundle()
        X, metrics = extract_34_features(tmp_path, voice_profile)
        state = load_baseline(username)

        prev_count = int(state.get("baseline_samples", 0))
        is_calibrating = prev_count < BASELINE_DAYS_REQUIRED

        if is_calibrating or set_baseline:
            if metrics["pitch_hz"] > 0:
                state["baseline_pitch_hz"] = _update_running_average(
                    state.get("baseline_pitch_hz"), prev_count, metrics["pitch_hz"]
                )
            state["baseline_jitter_pct"] = _update_running_average(
                state.get("baseline_jitter_pct"), prev_count, metrics["jitter_pct"]
            )
            state["baseline_shimmer_pct"] = _update_running_average(
                state.get("baseline_shimmer_pct"), prev_count, metrics["shimmer_pct"]
            )
            state["baseline_samples"] = prev_count + 1

        baseline_ready = int(state["baseline_samples"]) >= BASELINE_DAYS_REQUIRED
        state["baseline_ready"] = baseline_ready

        if is_calibrating:
            risk_level = "calibrating"
            severity_score = 0.0
        else:
            risk_level, severity_score = compute_risk_and_severity(bundle, X, metrics, state)

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pitch_hz": metrics["pitch_hz"],
            "jitter_pct": metrics["jitter_pct"],
            "shimmer_pct": metrics["shimmer_pct"],
            "severity_score": severity_score,
            "risk_level": risk_level,
        }
        state["history"].append(entry)
        save_baseline(state, username)

        return {
            "username": state["username"],
            "pitch_hz": metrics["pitch_hz"],
            "jitter_pct": metrics["jitter_pct"],
            "shimmer_pct": metrics["shimmer_pct"],
            "severity_score": severity_score,
            "risk_level": risk_level,
            "baseline_pitch_hz": state.get("baseline_pitch_hz"),
            "baseline_jitter_pct": state.get("baseline_jitter_pct"),
            "baseline_shimmer_pct": state.get("baseline_shimmer_pct"),
            "baseline_samples": state["baseline_samples"],
            "baseline_days_required": BASELINE_DAYS_REQUIRED,
            "baseline_ready": baseline_ready,
            "history": state["history"],
            "language": language,
            "voice_profile": voice_profile,
        }
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/advice")
def generate_advice(req: AdviceRequest) -> Dict[str, str]:
    lang = req.language.lower()

    if req.risk_level.lower() == "calibrating":
        day_num = min(req.baseline_samples, BASELINE_DAYS_REQUIRED)
        if lang.startswith("hi"):
            if day_num >= BASELINE_DAYS_REQUIRED:
                return {
                    "advice": (
                        f"दिन {day_num}/{BASELINE_DAYS_REQUIRED} पूरा हुआ! आपका व्यक्तिगत वॉइस बेसलाइन "
                        f"({req.baseline_pitch_hz} Hz) तैयार है। अगली जांच से आपकी आवाज़ की तुलना आपके अपने बेसलाइन से की जाएगी।"
                    )
                }
            return {
                "advice": (
                    f"बेसलाइन कैलिब्रेशन दिन {day_num}/{BASELINE_DAYS_REQUIRED} रिकॉर्ड हो गया है। "
                    f"आपकी सामान्य आवाज़ को समझने के लिए कुल 3 दिन रिकॉर्ड करें, उसके बाद व्यक्तिगत परिणाम शुरू होंगे।"
                )
            }
        if day_num >= BASELINE_DAYS_REQUIRED:
            return {
                "advice": (
                    f"Calibration Day {day_num} of {BASELINE_DAYS_REQUIRED} complete! Your personal voice baseline "
                    f"({req.baseline_pitch_hz} Hz) is now locked in. Starting with your next check-up, all scores "
                    f"will be measured against your own voice."
                )
            }
        return {
            "advice": (
                f"Baseline Calibration Day {day_num} of {BASELINE_DAYS_REQUIRED} saved. "
                f"Record for {BASELINE_DAYS_REQUIRED - day_num} more day(s) so Eco de Salud can learn your normal voice "
                f"and score future check-ups against your personal baseline."
            )
        }

    fallback = (
        "Your voice check shows elevated strain compared to your personal baseline. Rest your voice, stay hydrated, "
        "avoid shouting or throat clearing, and re-check later. Consult a doctor if hoarseness "
        "or vocal fatigue persists for more than a few days."
        if lang.startswith("en")
        else "आपके व्यक्तिगत बेसलाइन की तुलना में आवाज़ में तनाव के संकेत दिखे हैं। आवाज़ को आराम दें, पर्याप्त पानी पिएं, "
        "ज़ोर से बोलने या गला साफ़ करने से बचें और बाद में दोबारा जांच करें। यदि भारीपन कुछ दिनों से अधिक रहे तो डॉक्टर से संपर्क करें।"
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"advice": fallback}

    try:
        client = genai.Client(api_key=api_key, http_options={"timeout": 8000})
        lang_instruction = (
            "Respond in Hindi."
            if lang.startswith("hi")
            else ("Respond in Tamil." if lang.startswith("ta") else "Respond in English.")
        )
        prompt = (
            f"You are a voice-biomarker wellness assistant. {lang_instruction} "
            f"Give concise, practical non-diagnostic guidance in plain text (no markdown asterisks) "
            f"comparing the user's current voice against their personal 3-day baseline: "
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


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(index_path)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")