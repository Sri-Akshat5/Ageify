# Ageify — Model Evaluation Report (Measured Runs)

All models below were initialized from random weights (Kaiming initialization) and trained from scratch with zero pretrained weights.

## 1. Face Detection (`face_detection_cnn`)
- **Dataset:** WIDER FACE (`WIDER_train` + `WIDER_val` + `wider_face_split`)
- **Best Validation Loss:** `0.0909` (Epoch 10; early stopping triggered at Epoch 16)
- **ONNX Artifact:** `ai-engine/weights/face_detection.onnx` + `.manifest.json`
- **Status:** Trained & Exported

## 2. Facial Landmark Detection (`facial_landmarks_68_cnn`)
- **Dataset:** Kaggle Cropped Face Keypoints 68-pt (`landmarks_68/new_data`)
- **Epochs:** 50 (`val_loss` converged from `0.0199` → `0.0013`)
- **Measured Test Metrics:**
  - **Normalised Mean Error (NME):** `0.12671`
  - **Failure Rate @ 10%:** `0.4896`
- **ONNX Artifact:** `ai-engine/weights/facial_landmarks.onnx` + `.manifest.json`
- **Status:** Trained & Exported

## 3. Age Estimation (`age_estimation_resnet`)
- **Datasets:** AgeDB + UTKFace (identity-based split on AgeDB)
- **Best Validation Loss:** `8.2427` (Epoch 16; early stopping triggered at Epoch 23)
- **Measured Test Metrics:**
  - **MAE:** `8.6891` years
  - **RMSE:** `11.9864` years
  - **CS@3:** `0.2753` (27.53%)
  - **CS@5:** `0.4175` (41.75%)
  - **False Adult Acceptance Rate (FAAR @ 18):** `0.3816`
  - **False Adult Rejection Rate (FARR @ 18):** `0.0144`
  - **Calibrated 90% Conformal Margin:** `±19.517` years
- **ONNX Artifact:** `ai-engine/weights/age_estimation.onnx` + `.manifest.json`
- **Status:** Trained & Exported (requires Decision Engine safety margin; not calibrated for standalone production approval without further data/tuning)

## 4. Passive Liveness (`passive_antispoof_cnn`)
- **Status:** `MODEL_NOT_READY` (Untrained — awaiting complete anti-spoofing dataset; `CelebA_Spoof.zip.001` was incomplete).

