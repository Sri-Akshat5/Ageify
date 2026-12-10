# Ageify — Open-Source AI Age Verification

Self-hosted, privacy-first age estimation & verification platform built with **React + Tailwind CSS** and **Python (FastAPI + ONNX Runtime + OpenCV)**.

No biometric images are stored. Drop the REST API or Docker container directly into your own product.

---

## Features
- **Single-Image & Multi-Frame Verification:** `POST /api/v1/verify-age` accepts either `imageBase64` or `framesBase64` (5-frame median stabilization).
- **Quality & Consistency Gates:** Automatic single-face detection, blur/lighting checks, 68-point eye-landmark roll alignment, and horizontal-flip TTA.
- **Granular Age Groups & Optional Minimum Age:** Returns `estimatedAge`, tight `ageGroup` (`0-2`, `3-7`, `8-12`, `13-17`, `18-21`, `22-25`, `26-30`, `31-35`, `36-40`, `41-45`, `46-50`, `51-60`, `61+`), `confidence`, and optional `minimumAge` threshold check (`PASS` / `FAIL` / `ALTERNATIVE_VERIFICATION_REQUIRED`).
- **Ready-to-Use Camera & Upload UI:** Built-in face-centering oval guide, photo upload preview, and face bounding-box overlay.

---

## Quickstart (Local)

### 1. Setup AI Engine (Python 3.10+)
```bash
git clone https://github.com/Sri-Akshat5/Ageify.git
cd Ageify/ai-engine
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install huggingface_hub
python scripts/download_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(Downloads the pre-packaged ONNX models from [Sri-akshat5/Ageify](https://huggingface.co/Sri-akshat5/Ageify) into `ai-engine/weights/`.)*

### 2. Setup Frontend
```bash
cd frontend
npm install
npm run dev
```

### 3. One-Command Docker
```bash
docker compose up --build
```
Serves both the API and built UI on `http://localhost:7860`.

---

## Integrate Into Your Product (REST API)

### Request (`POST /api/v1/verify-age`)
```json
{
  "imageBase64": "data:image/jpeg;base64,...",
  "minimumAge": 18
}
```
*(Or pass `"framesBase64": ["...", "..."]` for multi-frame stabilization. `minimumAge` is optional.)*

### Response (`200 OK`)
```json
{
  "decision": "PASS",
  "estimatedAge": 29.1,
  "ageGroup": "26-30",
  "confidence": "HIGH",
  "framesAccepted": 4,
  "face": {
    "boundingBox": { "x": 274, "y": 140, "width": 131, "height": 227 },
    "detectionScore": 0.647
  },
  "minimumAge": 18,
  "ageThresholdPassed": true
}
```

### JavaScript / TypeScript Example
```ts
const res = await fetch("http://localhost:8000/api/v1/verify-age", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ imageBase64, minimumAge: 18 }),
});
const data = await res.json();
```

---

## Benchmark Results (Held-Out Stratified Test Set, n = 150)

Evaluated across 6 age groups (`0-12`, `13-17`, `18-25`, `26-40`, `41-60`, `61+`, 25 images each) on the identity-based AgeDB + UTKFace test split using `python -m evaluation.benchmark --per-bucket 25`:

| Metric | Value |
| :--- | :--- |
| **MAE** | **4.23 years** |
| **RMSE** | **6.14 years** |
| **CS@3 (within ±3 yrs)** | **53.3%** |
| **CS@5 (within ±5 yrs)** | **68.7%** |
| **False Adult Rejection Rate (18+)** | **0.0%** |
| **False Adult Acceptance Rate (18+)** | **20.0%** |

![Predicted vs Actual Age](docs/benchmarks/predicted_vs_actual.png)
![Cumulative Score Curve](docs/benchmarks/cumulative_score_curve.png)
![MAE by Age Group](docs/benchmarks/mae_by_age_group.png)
![18+ Confusion Matrix](docs/benchmarks/confusion_matrix_18plus.png)

---

## License & Model Terms
- **Source Code:** Apache 2.0 ([LICENSE](LICENSE)).
- **MiVOLO v2 ONNX (`Sam-Apostel/mivolo-v2-age-onnx`):** Apache 2.0.
- **Optional Custom / InsightFace Weights:** Subject to their original dataset/model licenses (WIDER FACE, AgeDB, UTKFace, InsightFace non-commercial research terms) if used.

---

**Developed by Akshat Srivastava** — [LinkedIn](https://www.linkedin.com/in/sriakshat5/) · [GitHub](https://github.com/sri-akshat5)
