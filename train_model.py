import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "voice_model.joblib")


def train():
    print("Downloading UCI voice biomarker dataset...")
    df = pd.read_csv(DATA_URL)

    # Align dataset units with backend/main.py librosa features:
    # MDVP:Fo(Hz) -> pitch_hz
    # MDVP:Jitter(%) in CSV is stored as a ratio (e.g. 0.0078 = 0.78%), so multiply by 100
    # MDVP:Shimmer in CSV is stored as a ratio (e.g. 0.0437 = 4.37%), so multiply by 100
    features = pd.DataFrame({
        "pitch_hz": df["MDVP:Fo(Hz)"],
        "jitter_pct": df["MDVP:Jitter(%)"] * 100.0,
        "shimmer_pct": df["MDVP:Shimmer"] * 100.0,
    })
    labels = df["status"]  # 0 = steady/healthy baseline, 1 = vocal instability detected

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"\nValidation Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, preds, target_names=["Steady (0)", "Instability (1)"]))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained model to: {MODEL_PATH}")


if __name__ == "__main__":
    train()