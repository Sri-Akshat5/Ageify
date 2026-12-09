from typing import List, Tuple
import torch
import torch.nn as nn

# Deterministic mapping from standard 68-point landmarks (0-indexed) to 56-point config:
# 14 contour + 6 left eye + 6 right eye + 4 left brow + 4 right brow + 8 nose + 14 lips = 56
MAPPING_68_TO_56: List[int] = (
    [0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 16]  # 14 face contour
    + list(range(36, 42))                             # 6 right/left eye
    + list(range(42, 48))                             # 6 left/right eye
    + [17, 18, 20, 21]                                # 4 eyebrow
    + [22, 23, 25, 26]                                # 4 eyebrow
    + [27, 28, 29, 30, 31, 32, 34, 35]                # 8 nose
    + [48, 49, 50, 51, 52, 53, 54, 55, 57, 59, 60, 62, 64, 66]  # 14 lips
)


class CustomLandmarkCNN(nn.Module):
    """Custom CNN for 68-point facial landmark coordinates + per-landmark visibility scores.

    Input: (B, 3, 224, 224)
    Output: (B, 68 * 3) -> [x_norm, y_norm, visibility_logit] for each of 68 landmarks.
    """

    def __init__(self, num_landmarks: int = 68):
        super().__init__()
        self.num_landmarks = num_landmarks
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_landmarks * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        out = self.regressor(feat)
        return out.view(-1, self.num_landmarks, 3)


def convert_68_to_56(landmarks_68: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
    if len(landmarks_68) != 68:
        raise ValueError(f"Expected 68 landmarks, got {len(landmarks_68)}")
    return [landmarks_68[idx] for idx in MAPPING_68_TO_56]

