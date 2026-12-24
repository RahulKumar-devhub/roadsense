"""
RoadSense API — road surface classification from smartphone inertial sensors.

Classes: Normal Road / Bump (Speed Breaker) / Pothole
Model: Random Forest trained at startup on clearly-labelled DEMO synthetic
windows that mimic the signal shapes described in the academic report
(RoadSens-4M: 100 Hz tri-axial accelerometer + gyroscope, 1.0 s windows,
statistical + spectral features). This is a demonstration model — it is
NOT trained on the real RoadSens-4M dataset in this deployment.
"""
import csv
import io
import math
import os
import random

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)

LABELS = ["Normal Road", "Bump", "Pothole"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def synth_window(label, rng, n=100):
    """Generate one 1-second 100 Hz demo window for a class."""
    t = np.arange(n) / 100.0
    noise = lambda s: rng.normal(0, s, n)
    rough = rng.uniform(0.12, 0.42)
    acc_x = noise(rough)
    acc_y = noise(rough)
    acc_z = 9.81 + noise(rough * 1.25) + rng.uniform(0, 0.35) * np.sin(2 * np.pi * rng.uniform(6, 14) * t)
    gyro_x = noise(0.03)
    gyro_y = noise(0.03)
    gyro_z = noise(0.02)
    if label == 1:  # Bump: smooth symmetric hump in vertical accel + pitch
        centre = rng.uniform(0.35, 0.65)
        width = rng.uniform(0.10, 0.16)
        amp = rng.uniform(1.3, 4.2)
        hump = amp * np.exp(-((t - centre) ** 2) / (2 * width ** 2))
        acc_z = acc_z + hump - 0.45 * amp * np.exp(-((t - centre - 0.28) ** 2) / (2 * width ** 2))
        gyro_y = gyro_y + rng.uniform(0.25, 0.5) * np.sin(2 * np.pi * (t - centre) / 0.55) * np.exp(-((t - centre) ** 2) / 0.08)
        acc_y = acc_y - 0.35 * hump / amp
    elif label == 2:  # Pothole: sharp drop then sharp impact spike, high kurtosis
        centre = rng.uniform(0.35, 0.6)
        drop = rng.uniform(1.6, 4.8)
        spike = rng.uniform(2.4, 7.5)
        acc_z = acc_z - drop * np.exp(-((t - centre) ** 2) / (2 * 0.035 ** 2))
        acc_z = acc_z + spike * np.exp(-((t - centre - 0.11) ** 2) / (2 * 0.028 ** 2))
        acc_x = acc_x + rng.uniform(0.6, 1.4) * np.exp(-((t - centre - 0.11) ** 2) / (2 * 0.04 ** 2)) * rng.choice([-1, 1])
        gyro_x = gyro_x + rng.uniform(0.3, 0.7) * np.sin(2 * np.pi * (t - centre) / 0.3) * np.exp(-((t - centre - 0.05) ** 2) / 0.03)
    return np.column_stack([acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z])


def extract_features(window):
    """Statistical + spectral features per channel (report-style pipeline)."""
    feats = []
    mag_acc = np.sqrt((window[:, :3] ** 2).sum(axis=1))
    mag_gyro = np.sqrt((window[:, 3:] ** 2).sum(axis=1))
    cols = [window[:, i] for i in range(6)] + [mag_acc, mag_gyro]
    for col in cols:
        mean, std = float(col.mean()), float(col.std())
        centred = col - mean
        skew = float((centred ** 3).mean() / (std ** 3 + 1e-9))
        kurt = float((centred ** 4).mean() / (std ** 4 + 1e-9))
        rms = float(np.sqrt((col ** 2).mean()))
        p2p = float(col.max() - col.min())
        fft = np.abs(np.fft.rfft(centred))
        spectral = float((fft ** 2).sum())
        dom_freq = float(np.argmax(fft[1:]) + 1) if len(fft) > 1 else 0.0
        feats += [mean, std, rms, p2p, skew, kurt, spectral, dom_freq]
    return np.array(feats, dtype=float)


def train_demo_model():
    rng = np.random.default_rng(42)
    X, y = [], []
    for label in range(3):
        for _ in range(500):
            X.append(extract_features(synth_window(label, rng)))
            y.append(label)
    X, y = np.array(X), np.array(y)
    scaler = StandardScaler().fit(X)
    model = RandomForestClassifier(n_estimators=160, max_depth=7, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(scaler.transform(X), y)
    acc = float(model.score(scaler.transform(X), y))
    return model, scaler, acc


MODEL, SCALER, TRAIN_ACC = train_demo_model()


def predict_window(window):
    feats = extract_features(window).reshape(1, -1)
    proba = MODEL.predict_proba(SCALER.transform(feats))[0]
    idx = int(np.argmax(proba))
    return {
        "prediction": LABELS[idx],
        "confidence": round(float(proba[idx]) * 100, 1),
        "probabilities": {LABELS[i]: round(float(proba[i]) * 100, 1) for i in range(3)},
        "model": "Random Forest (demo model trained on synthetic windows)",
        "demo": True,
    }


def window_from_samples(samples):
    rows = []
    for s in samples:
        if isinstance(s, dict):
            rows.append([float(s.get(c, 0.0)) for c in CHANNELS])
        else:
            rows.append([float(v) for v in list(s)[:6]])
    arr = np.array(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 10 or arr.shape[1] < 6:
        raise ValueError("Need at least 10 samples with 6 channels")
    return arr[:, :6]


@app.get("/")
def root():
    return jsonify(service="RoadSense API", status="ok", demo_model=True,
                   endpoints=["/api/health", "/api/predict", "/api/analyze-csv", "/api/sample-csv"])


@app.get("/api/health")
def health():
    return jsonify(ok=True, service="RoadSense API", model="Random Forest",
                   demo_model=True, demo_train_accuracy=round(TRAIN_ACC * 100, 1),
                   classes=LABELS)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        if "samples" in data:
            window = window_from_samples(data["samples"])
        elif "scenario" in data:
            label = {"normal": 0, "bump": 1, "pothole": 2}.get(str(data["scenario"]).lower())
            if label is None:
                return jsonify(error="scenario must be normal, bump or pothole"), 400
            seed = int(data.get("seed", random.randint(0, 10 ** 6)))
            window = synth_window(label, np.random.default_rng(seed))
        else:
            return jsonify(error="Send {samples:[...]} or {scenario:'normal|bump|pothole'}"), 400
    except Exception as exc:
        return jsonify(error=str(exc)), 400
    result = predict_window(window)
    result["samples_used"] = int(window.shape[0])
    return jsonify(result)


@app.post("/api/analyze-csv")
def analyze_csv():
    if "file" not in request.files:
        return jsonify(error="Upload a CSV file as form field 'file'"), 400
    raw = request.files["file"].read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    if not reader.fieldnames:
        return jsonify(error="CSV has no header row"), 400
    cols = {c.lower().strip(): c for c in reader.fieldnames}
    missing = [c for c in CHANNELS if c not in cols]
    if missing:
        return jsonify(error=f"Missing columns: {', '.join(missing)}. "
                             f"Expected header: {','.join(CHANNELS)}"), 400
    rows = []
    for row in reader:
        try:
            rows.append([float(row[cols[c]]) for c in CHANNELS])
        except (TypeError, ValueError):
            continue
    if len(rows) < 100:
        return jsonify(error=f"Only {len(rows)} valid rows; need at least 100 (1 second at 100 Hz)"), 400
    arr = np.array(rows, dtype=float)
    windows, counts = [], {label: 0 for label in LABELS}
    for start in range(0, len(arr) - 99, 50):  # 1 s window, 50% overlap
        res = predict_window(arr[start:start + 100])
        counts[res["prediction"]] += 1
        windows.append({"start_sample": start, **res})
    return jsonify(rows=len(rows), windows_analyzed=len(windows),
                   summary=counts, windows=windows[:200], demo=True)


@app.get("/api/sample-csv")
def sample_csv():
    rng = np.random.default_rng(7)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(CHANNELS)
    for label in (0, 1, 2):
        for row in synth_window(label, rng):
            writer.writerow([round(float(v), 4) for v in row])
    return app.response_class(out.getvalue(), mimetype="text/csv",
                              headers={"Content-Disposition": "attachment; filename=roadsense-sample.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
