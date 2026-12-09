# Ageify — Complete System Explanation & Interview Guide

Use this guide to explain every module, architectural trade-off, math formula, and security control in technical interviews.

---

## 1. Elevator Pitch (30 Seconds)
> "Ageify is a self-hosted, multi-tenant biometric age assurance and face liveness platform. It uses a **React + TypeScript Web SDK** for camera capture and Canvas landmark rendering, a **Java 21 Spring Boot** core for auth, Redis-backed session integrity, WebSocket streaming, and the final Verification Decision Engine, and a **Python FastAPI + PyTorch + ONNX Runtime** AI engine where all 4 vision models—Face Detection, 68/56-pt Landmarks, Age Estimation, and Passive Anti-Spoofing—are custom CNN/ResNet architectures trained from scratch with zero third-party biometric APIs or pretrained weights."

---

## 2. Why This Split Architecture? (Java + Python)
- **Java 21 + Spring Boot (`backend/`):** Handles high-concurrency API gateway traffic, JWT/API-key auth, RBAC, multi-tenant SQL isolation (MySQL + Flyway), Redis session state/rate-limiting, WebSocket orchestration, HMAC-signed webhooks, and the deterministic **Verification Decision Engine**.
- **Python + FastAPI + ONNX Runtime (`ai-engine/`):** Keeps PyTorch training/evaluation and OpenCV computer vision isolated in a replaceable microservice. Production inference runs on **ONNX Runtime** (CPU-compatible by default, CUDA-optional) so Python training dependencies don't bloat inference.
- **Strict Fail-Closed Design:** If an ONNX model file is missing, FastAPI returns `HTTP 503 MODEL_NOT_READY` instead of returning fake/mocked predictions.

---

## 3. Module-by-Module Deep Dive

### A. Face Detection Engine (`face_detection/model.py`, `train_face_detection.py`)
- **Architecture:** `CustomFaceDetectorCNN` — an anchor-free 20×20 grid CNN taking `3×320×320` RGB input and outputting `(5, 20, 20)` = `[objectness_logit, cx_offset, cy_offset, w_norm, h_norm]` per cell.
- **Post-Processing:** Sigmoid decoding + OpenCV Non-Maximum Suppression (`cv2.dnn.NMSBoxes`) to count faces and reject multi-person frames (`faceCount != 1`).
- **Dataset:** WIDER FACE (`wider_face_train_bbx_gt.txt` / `val`).

### B. Facial Landmark Engine (`facial_landmarks/model.py`, `train_landmarks.py`)
- **Architecture:** `CustomLandmarkCNN` — 5-stage strided CNN + AdaptiveAvgPool + MLP predicting `68 × 3` (`x_norm`, `y_norm`, `visibility_logit`) from a `224×224` face crop.
- **Loss:** Smooth L1 on `(x, y)` coordinates + `0.1 × BCEWithLogitsLoss` on visibility.
- **68 → 56 Point Mapping:** `MAPPING_68_TO_56` deterministically maps standard 68-point annotations to the 56-point layout (14 contour, 6+6 eyes, 4+4 brows, 8 nose, 14 lips).
- **Metric:** Normalised Mean Error (NME) normalized by inter-ocular distance (landmarks 36 and 45).

### C. Mathematical Face Quality Assessment (`face_quality/assessor.py`)
Pure OpenCV math (no ML needed, deterministic and fast):
- **Sharpness / Motion Blur:** Variance of Laplacian (`cv2.Laplacian(gray, CV_64F).var() < 60.0` → `HOLD_STEADY`).
- **Exposure:** Mean grayscale intensity + overexposed (`>= 245`) and underexposed (`<= 20`) pixel ratios → `IMPROVE_LIGHTING`.
- **Framing & Distance:** Face bounding box area ratio (`< 0.06` → `MOVE_CLOSER`, `> 0.65` → `MOVE_FARTHER`) and edge margins (`KEEP_FACE_INSIDE_FRAME`).
- **Head Pose & Occlusion:** Yaw/pitch/roll thresholds (`LOOK_STRAIGHT`) and mean landmark visibility (`REMOVE_OBSTRUCTION`).

### D. Age Estimation & Uncertainty Calibration (`age_estimation/models.py`, `train_age.py`)
- **3 Benchmarked Architectures:** `LightweightAgeCNN`, `CustomResNet18Age`, and `OrdinalResNet18Age` (K-1 binary classifiers for ordinal age).
- **Data Leakage Prevention:** `identity_based_split` uses `GroupShuffleSplit` on person IDs (e.g., AgeDB actor names) so the same person never appears in both train and validation/test sets.
- **Conformal Prediction Calibration (`calibrate_conformal_margin`):** Instead of inventing fake "confidence %", we compute the empirical 90th-percentile absolute residual `|y_true - y_pred|` on the held-out validation set. That calibrated margin (`±19.52` years on our baseline run) forms `[estimatedAge - margin, estimatedAge + margin]`.
- **Live Video Aggregation (`video_processing/aggregator.py`):** Streams 2–5 fps over WebSocket, filters out low-quality frames, computes median + quality-weighted mean, and flags high variance (`std > 6.0`). Frame agreement is never confused with calibrated age confidence.

### E. Active Liveness Engine (`active_liveness/analyzer.py`, `validator.py`)
Server issues a random challenge sequence + nonce per session:
- **Eye Blink (EAR):** `EAR = (||p1-p5|| + ||p2-p4||) / (2 * ||p0-p3||)` using 6 eye landmarks; detects `OPEN → CLOSED (< 0.21) → OPEN (> 0.25)` state transition.
- **Mouth Open / Smile (MAR):** Ratio of vertical lip opening to horizontal mouth width.
- **Head Pose (Yaw, Pitch, Roll):** `cv2.solvePnP` maps 6 2D facial landmarks (nose tip, chin, eye corners, mouth corners) to a canonical 3D face model, then `cv2.RQDecomp3x3` extracts Euler angles.
- **Anti-Replay:** Rejects non-monotonic timestamps (`timestamps_ms[i] <= timestamps_ms[i-1]`).

### F. Passive Liveness & Temporal Check (`passive_liveness/model.py`, `temporal.py`)
- **Spatial Model:** `PassiveAntiSpoofCNN` classifies genuine vs. presentation attacks (printed photo, screen replay, mask), evaluated with **APCER** (Attack Presentation Classification Error Rate), **BPCER** (Bona Fide Presentation Classification Error Rate), and **ROC-AUC**.
- **Temporal Optical Flow:** `cv2.calcOpticalFlowFarneback` measures frame-to-frame pixel motion; near-zero motion (`< 0.02 px`) flags a frozen stream or static photo.

### G. Verification Decision Engine (`VerificationDecisionEngine.java`)
Combines all 7 signals into 6 explicit outcomes:
1. `SESSION_EXPIRED` if TTL elapsed.
2. `FAIL` if nonce, monotonic sequence, or frame-hash replay check fails, or if active/passive liveness fails, or if `intervalUpper < minimumAge`.
3. `RETRY_REQUIRED` if face detection, single-face check, quality, or landmark reliability fails.
4. `PASS` **only** when `intervalLower > minimumAge` (calibrated lower bound strictly exceeds threshold).
5. `ALTERNATIVE_VERIFICATION_REQUIRED` when `minimumAge` falls inside `[intervalLower, intervalUpper]` (including `estimatedAge == minimumAge`).
6. `INCONCLUSIVE` when age estimation is unavailable.

---

## 4. Top Interview Questions & Answers

1. **Q: Why not approve a user when `estimatedAge == 18` and `minimumAge == 18`?**
   *A:* Visual age estimation has inherent error (e.g., MAE ~8.7 yrs). Approving at the exact boundary causes a ~50% False Adult Acceptance Rate on 17-year-olds. By requiring `intervalLower > minimumAge` using split-conformal calibration, we bound false adult acceptance and route borderline cases to `ALTERNATIVE_VERIFICATION_REQUIRED`.

2. **Q: How do you prevent someone from replaying a recorded video or re-sending frames to your WebSocket?**
   *A:* Three layers in `SessionIntegrityService.java` + Redis: (1) short-lived server-issued nonce per session, (2) strictly monotonic `sequenceNumber` check, and (3) SHA-256 hash deduplication of every frame (`session:{id}:hashes`). Combined with server-issued random active liveness challenges, static replays fail. We also explicitly document that browser `MediaDevices` cannot cryptographically attest against OS-level virtual cameras, which requires native mobile platform attestation.

3. **Q: How do you ensure tenant isolation and biometric privacy?**
   *A:* Every DB table has `customer_id` enforced via `TenantContext` populated by `AuthFilter` from JWT/hashed API keys. Raw facial images, video frames, and landmark coordinates are processed in memory and discarded—only audit/decision metadata is persisted.

4. **Q: Why split datasets by identity instead of random row splitting?**
   *A:* Datasets like AgeDB have multiple photos of the same actor. Random splitting leaks identity features (hair, bone structure, lighting) into the test set, artificially inflating accuracy. `GroupShuffleSplit` guarantees zero identity overlap between train, val, and test.

