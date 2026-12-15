import glob
import os
import joblib
import librosa
import numpy as np
import pandas as pd
import wfdb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOICED_DIR = os.path.join(BASE_DIR, "voiced_raw")
REAL_WORLD_DIR = os.path.join(BASE_DIR, "real_world_data")
MODEL_PATH = os.path.join(BASE_DIR, "voice_model.joblib")
FEATURES_CSV = os.path.join(BASE_DIR, "extracted_raw_features.csv")


def extract_features_from_array(y: np.ndarray, sr: int):
    y = np.asarray(y, dtype=np.float32).flatten()
    if len(y) < 1024 or float(np.max(np.abs(y))) < 1e-6:
        return None

    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) < 1024:
        y_trimmed = y

    peak = float(np.max(np.abs(y_trimmed)))
    if peak < 1e-6:
        return None
    y_norm = y_trimmed / peak

    rms = librosa.feature.rms(y=y_norm)[0]
    f0 = librosa.yin(y_norm, fmin=65, fmax=500, sr=sr, hop_length=512)
    voiced_f0 = f0[(f0 > 65) & (f0 < 500)]

    if len(voiced_f0) < 2:
        return None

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

    feats = {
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


def load_physionet_voiced():
    os.makedirs(VOICED_DIR, exist_ok=True)
    hea_files = sorted(glob.glob(os.path.join(VOICED_DIR, "*.hea")))
    if len(hea_files) < 10:
        print("Downloading raw PhysioNet VOICED audio database...")
        wfdb.dl_database("voiced", dl_dir=VOICED_DIR)
        hea_files = sorted(glob.glob(os.path.join(VOICED_DIR, "*.hea")))

    rows = []
    for hea in hea_files:
        rec_name = os.path.splitext(hea)[0]
        try:
            record = wfdb.read_record(rec_name)
            comments_text = " ".join(record.comments or []).lower()
            label = 0 if "healthy" in comments_text else 1

            if record.p_signal is None or record.p_signal.size == 0:
                continue

            feats = extract_features_from_array(record.p_signal[:, 0], int(record.fs))
            if feats:
                feats["label"] = label
                feats["source"] = "physionet_voiced"
                rows.append(feats)
        except Exception as e:
            print(f"Skipping {os.path.basename(rec_name)}: {e}")

    return rows


def load_real_world_wavs():
    os.makedirs(os.path.join(REAL_WORLD_DIR, "healthy"), exist_ok=True)
    os.makedirs(os.path.join(REAL_WORLD_DIR, "strained"), exist_ok=True)

    rows = []
    for folder, label in [("healthy", 0), ("strained", 1)]:
        for wav in glob.glob(os.path.join(REAL_WORLD_DIR, folder, "*.wav")):
            try:
                y, sr = librosa.load(wav, sr=8000, duration=10.0)
                feats = extract_features_from_array(y, sr)
                if feats:
                    feats["label"] = label
                    feats["source"] = "smartphone_real"
                    rows.append(feats)
            except Exception as e:
                print(f"Skipping {wav}: {e}")
    return rows


def train():
    rows = load_physionet_voiced()
    custom_rows = load_real_world_wavs()
    if custom_rows:
        print(f"Added {len(custom_rows)} real-world smartphone recordings.")
        rows.extend(custom_rows)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No audio features extracted.")

    df.to_csv(FEATURES_CSV, index=False)
    feature_cols = [c for c in df.columns if c not in ("label", "source")]
    X = df[feature_cols]
    y = df["label"]

    print(f"Dataset size: {len(df)} samples | Features: {len(feature_cols)}")
    print("Class counts:", y.value_counts().to_dict())

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=42
        ),
        "RBF_SVM": SVC(
            C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name = None
    best_score = -1.0
    best_pipeline = None

    print("\n--- 5-Fold Stratified Cross-Validation ---")
    for name, clf in candidates.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        scores = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "f1_weighted"])
        mean_acc = float(np.mean(scores["test_accuracy"]))
        std_acc = float(np.std(scores["test_accuracy"]))
        mean_f1 = float(np.mean(scores["test_f1_weighted"]))
        print(f"{name:14s} | Acc: {mean_acc*100:5.2f}% (+/- {std_acc*100:4.2f}%) | Weighted F1: {mean_f1:.3f}")
        if mean_acc > best_score:
            best_score = mean_acc
            best_name = name
            best_pipeline = pipe

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    best_pipeline.fit(X_train, y_train)
    preds = best_pipeline.predict(X_test)

    print(f"\nBest model: {best_name} (5-fold CV acc: {best_score*100:.2f}%)")
    print(classification_report(y_test, preds, target_names=["Healthy (0)", "Vocal Strain (1)"]))

    best_pipeline.fit(X, y)
    joblib.dump({"pipeline": best_pipeline, "feature_cols": feature_cols}, MODEL_PATH)
    print(f"Saved bundle to: {MODEL_PATH}")


if __name__ == "__main__":
    train()