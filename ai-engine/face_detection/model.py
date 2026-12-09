import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomFaceDetectorCNN(nn.Module):
    """Lightweight anchor-free grid face detector trained from scratch.

    Input: (B, 3, 320, 320)
    Output: (B, 5, 20, 20) -> [obj_logit, cx_offset, cy_offset, w_norm, h_norm] per grid cell.
    """

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBNReLU(3, 32, stride=2),    # 160x160
            ConvBNReLU(32, 32, stride=1),
            ConvBNReLU(32, 64, stride=2),   # 80x80
            ConvBNReLU(64, 64, stride=1),
            ConvBNReLU(64, 128, stride=2),  # 40x40
            ConvBNReLU(128, 128, stride=1),
            ConvBNReLU(128, 256, stride=2), # 20x20
            ConvBNReLU(256, 256, stride=1),
        )
        self.head = nn.Sequential(
            ConvBNReLU(256, 128, stride=1),
            nn.Conv2d(128, 5, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

