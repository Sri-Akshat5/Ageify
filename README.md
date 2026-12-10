<div align="center">

# Ageify

### AI-Powered Age Estimation & Verification

**Privacy by Design. Intelligence at the Edge. Control in Your Hands.**

Open-source, self-hosted age assurance powered by computer vision and AI.

![License](https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=flat-square&logo=onnx)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker)
![Privacy](https://img.shields.io/badge/Privacy-First-16A34A?style=flat-square)

[Getting Started](#getting-started) · [Architecture](#system-architecture) · [API Reference](#api-reference) · [Benchmarks](#performance--benchmarks) · [AI Models](https://huggingface.co/Sri-akshat5/Ageify)

</div>

---

## Overview

**Ageify** is an open-source, AI-powered facial age estimation and threshold evaluation platform designed for integration into modern digital products without relying on external cloud inference services.

Built with **React, Tailwind CSS, FastAPI, ONNX Runtime and OpenCV**, Ageify combines facial analysis, image quality assessment and multi-frame inference through a unified REST API.

- **Privacy First:** No persistent storage of biometric images by the application.
- **Developer First:** Simple REST API and containerized deployment.
- **Infrastructure Independence:** Run inference on your own infrastructure.

## Key Capabilities

| Capability | Description |
| :--- | :--- |
| AI Age Estimation | ONNX-based facial age inference. |
| Threshold Evaluation | Configurable minimum-age requirements. |
| Multi-Frame Inference | Five-frame median stabilization. |
| Face Detection | Single-face validation. |
| Quality Assessment | Blur and lighting checks. |
| Facial Alignment | 68-point eye-landmark roll correction. |
| Test-Time Augmentation | Horizontal-flip inference. |
| Confidence Assessment | Confidence indicators and alternative verification outcomes. |
| Interactive UI | Camera capture, face-centering guide, upload preview and bounding-box overlay. |
| Self-Hosted Deployment | Local or Docker-based deployment. |

## Potential Use Cases

Age-restricted platforms, gaming, social media, e-commerce, digital onboarding, parental controls and computer vision research. For regulated or high-risk applications, use appropriate alternative verification methods rather than relying on facial age estimation alone.

## System Architecture

```mermaid
flowchart TD
    A[Client Application] --> B[React Web Interface]
    A --> C[REST API]
    B --> C
    C --> D[FastAPI Backend]
    D --> E[Image Decoding and Validation]
    E --> F[Face Detection]
    F --> G[Image Quality Assessment]
    G --> H{Quality Accepted?}
    H -->|No| I[RETRY_REQUIRED]
    H -->|Yes| J[Facial Landmark Alignment]
    J --> K[ONNX Age Inference]
    K --> L[Test-Time Augmentation]
    L --> M[Prediction Aggregation]
    M --> N[Age and Confidence Assessment]
    N --> T{Minimum Age Provided?}
    T -->|No| V[VERIFIED]
    T -->|Yes| O[Threshold Decision Engine]
    O --> P[PASS]
    O --> Q[FAIL]
    O --> R[ALTERNATIVE_VERIFICATION_REQUIRED]
    P --> S[Structured API Response]
    Q --> S
    R --> S
    I --> S
    V --> S
    classDef success fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef danger fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef warning fill:#fef3c7,stroke:#d97706,color:#78350f
    class P,V success
    class Q danger
    class I,R warning
```

*Conceptual inference pipeline.*

### Technology Stack

| Layer | Technology |
| :--- | :--- |
| Frontend | React, Tailwind CSS |
| Backend | Python, FastAPI |
| AI Inference | ONNX Runtime |
| Age Estimation | MiVOLO v2 |
| Computer Vision | OpenCV |
| Model Distribution | Hugging Face Hub |
| API | REST, JSON |
| Deployment | Docker, Docker Compose |

## Age Verification Pipeline

1. Capture or upload facial images.
2. Decode and validate inputs.
3. Detect and validate a single face.
4. Assess blur and lighting.
5. Align facial orientation using landmarks.
6. Run ONNX inference and horizontal-flip augmentation.
7. Aggregate predictions and assess frame consistency.
8. Evaluate confidence and optional age threshold.
9. Return a structured API response.

### Verification Outcomes

| Decision | Description | Recommended Client Action |
| :--- | :--- | :--- |
| `VERIFIED` | Age estimation completed without a minimum-age threshold. | Consume the estimated age and age group. |
| `PASS` | Estimated age satisfies the threshold under the decision policy. | Proceed according to the application's age assurance policy. |
| `FAIL` | Estimated age does not satisfy the threshold under the decision policy. | Restrict access or offer another verification method. |
| `RETRY_REQUIRED` | Face detection, image quality or frame consistency validation failed. | Request a new image or frame sequence. |
| `ALTERNATIVE_VERIFICATION_REQUIRED` | Threshold evaluation is inconclusive. | Initiate an alternative verification method. |

### Supported Age Groups

`0-2` · `3-7` · `8-12` · `13-17` · `18-21` · `22-25` · `26-30` · `31-35` · `36-40` · `41-45` · `46-50` · `51-60` · `61+`

## Getting Started

### Option 1 — Docker

```bash
git clone https://github.com/Sri-Akshat5/Ageify.git
cd Ageify
docker compose up --build
```

Access the API and built UI at `http://localhost:7860`.

### Option 2 — Local Development

Requires Python 3.10+, Node.js, npm and Git.

```bash
git clone https://github.com/Sri-Akshat5/Ageify.git
cd Ageify/ai-engine
python -m venv .venv
```

Windows: `.venv\Scripts\activate`

Linux/macOS: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
pip install huggingface_hub
python scripts/download_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Model weights are downloaded from [Ageify on Hugging Face](https://huggingface.co/Sri-akshat5/Ageify) into `ai-engine/weights/`.

In a separate terminal, from the repository root:

```bash
cd frontend
npm install
npm run dev
```

## API Reference

```http
POST /api/v1/verify-age
Content-Type: application/json
```

| Parameter | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `imageBase64` | String | Conditional | Base64-encoded image. |
| `framesBase64` | Array | Conditional | Frames for stabilized inference. |
| `minimumAge` | Integer | No | Minimum-age threshold. |

Provide either `imageBase64` or `framesBase64`.

### Single-Image Request

```json
{"imageBase64": "data:image/jpeg;base64,...", "minimumAge": 18}
```

### Multi-Frame Request

```json
{
  "framesBase64": ["...", "...", "...", "...", "..."],
  "minimumAge": 18
}
```

### Example Response — Multi-Frame Verification

**HTTP 200 OK**

```json
{
  "decision": "PASS",
  "estimatedAge": 29.1,
  "ageGroup": "26-30",
  "confidence": "HIGH",
  "framesAccepted": 4,
  "face": {
    "boundingBox": {"x": 274, "y": 140, "width": 131, "height": 227},
    "detectionScore": 0.647
  },
  "minimumAge": 18,
  "ageThresholdPassed": true
}
```

| Response Field | Description |
| :--- | :--- |
| `decision` | Decision outcome. |
| `estimatedAge` | Numerical age estimate. |
| `ageGroup` | Predicted age range. |
| `confidence` | Prediction confidence indicator. |
| `framesAccepted` | Number of accepted frames. |
| `face.boundingBox` | Detected face coordinates. |
| `face.detectionScore` | Face detection score. |
| `minimumAge` | Requested threshold. |
| `ageThresholdPassed` | Threshold evaluation result. |

## Integration Examples

### cURL

```bash
curl -X POST http://localhost:8000/api/v1/verify-age \
  -H 'Content-Type: application/json' \
  -d '{"imageBase64":"data:image/jpeg;base64,...","minimumAge":18}'
```

### JavaScript / TypeScript

```ts
async function verifyAge(imageBase64: string, minimumAge = 18) {
  const response = await fetch('http://localhost:8000/api/v1/verify-age', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ imageBase64, minimumAge })
  });
  if (!response.ok) throw new Error(`Request failed: ${response.status}`);
  return response.json();
}
```

### Python

```python
import requests

response = requests.post(
    'http://localhost:8000/api/v1/verify-age',
    json={'imageBase64': image_base64, 'minimumAge': 18},
    timeout=30
)
response.raise_for_status()
print(response.json())
```

## Performance & Benchmarks

Reported evaluation on a held-out, stratified identity-based AgeDB + UTKFace test split: 150 images, 25 per age bucket (`0-12`, `13-17`, `18-25`, `26-40`, `41-60`, `61+`).

| Metric | Result |
| :--- | ---: |
| MAE | **4.23 years** |
| RMSE | **6.14 years** |
| CS@3 | **53.3%** |
| CS@5 | **68.7%** |
| False Adult Rejection Rate (18+) | **0.0%** |
| False Adult Acceptance Rate (18+) | **20.0%** |

<table>
<tr><td><b>Predicted vs Actual Age</b><br/><img src="docs/benchmarks/predicted_vs_actual.png" width="100%"/></td><td><b>Cumulative Score Curve</b><br/><img src="docs/benchmarks/cumulative_score_curve.png" width="100%"/></td></tr>
<tr><td><b>MAE by Age Group</b><br/><img src="docs/benchmarks/mae_by_age_group.png" width="100%"/></td><td><b>18+ Confusion Matrix</b><br/><img src="docs/benchmarks/confusion_matrix_18plus.png" width="100%"/></td></tr>
</table>

### Reproduce the Benchmark

```bash
cd ai-engine
python -m evaluation.benchmark --per-bucket 25
```

These results are limited to the reported test set and are not universal accuracy guarantees. The 20% false adult acceptance rate highlights the need for further calibration, larger-scale evaluation and alternative verification before high-risk deployment.

## Privacy & Security

- No persistent storage of facial images by the application.
- Self-hosted inference without mandatory third-party inference services.
- Infrastructure-level control over data processing.
- Alternative verification for inconclusive threshold evaluations.

Production operators should implement HTTPS, authentication, rate limiting, request-size restrictions, secure logging and appropriate retention policies. Facial age estimation does not establish identity, date of birth or proof of liveness.

## Development Roadmap

Proposed future enhancements:

- [ ] Passive liveness and spoof detection
- [ ] Adaptive threshold calibration and improved underage detection
- [ ] Expanded demographic and fairness evaluation
- [ ] Larger-scale benchmarking
- [ ] GPU acceleration
- [ ] API authentication and rate limiting
- [ ] Android, iOS and JavaScript SDKs
- [ ] Monitoring and automated model evaluation

## AI Models & Resources

Pre-packaged ONNX weights: [Explore Ageify on Hugging Face](https://huggingface.co/Sri-akshat5/Ageify).

## Contributing

Contributions are welcome. Fork the repository, create a feature branch, implement and test changes, and submit a pull request.

## License & Model Terms

| Component | License / Terms |
| :--- | :--- |
| Ageify source code | [Apache 2.0](LICENSE) |
| MiVOLO v2 ONNX (`Sam-Apostel/mivolo-v2-age-onnx`) | Apache 2.0, as reported by the model repository |
| Optional custom / InsightFace weights | Applicable original model and dataset terms, including non-commercial research restrictions where applicable |
| WIDER FACE, AgeDB, UTKFace | Original dataset terms |

The source code license does not automatically grant commercial rights to third-party weights or datasets. Review applicable terms before commercial deployment.

---

<div align="center">

**Built for Developers. Designed for Privacy.**

Developed by **Akshat Srivastava**

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github)](https://github.com/sri-akshat5)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/sriakshat5/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface)](https://huggingface.co/Sri-akshat5/Ageify)

If you find this project useful, consider giving it a ⭐.

</div>
