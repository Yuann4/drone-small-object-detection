import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(), nn.Conv2d(hidden, channels, 1, bias=False)
        )

    def forward(self, x):
        pooled = self.fc(F.adaptive_avg_pool2d(x, 1)) + self.fc(F.adaptive_max_pool2d(x, 1))
        return x * pooled.sigmoid()


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        pooled = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * self.conv(pooled).sigmoid()


class CBAM(nn.Module):
    """Woo et al., 2018."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


class CoordAttention(nn.Module):
    """Hou et al., 2021. Pools along each axis separately, so the weights keep position information.

    The layers are created on the first forward pass, because Ultralytics does not pass the
    channel count to custom modules. It runs one when it builds the model, before the optimizer.
    """

    def __init__(self, _channels=None, _out=None, reduction=16):
        super().__init__()
        self.reduction = reduction
        self.act = nn.Hardswish()
        self.channels = None

    def build(self, c, like):
        hidden = max(1, c // self.reduction)
        self.conv1 = nn.Conv2d(c, hidden, 1).to(like)
        self.bn1 = nn.BatchNorm2d(hidden).to(like)
        self.conv_h = nn.Conv2d(hidden, c, 1).to(like)
        self.conv_w = nn.Conv2d(hidden, c, 1).to(like)
        self.channels = c

    def forward(self, x):
        _, c, h, w = x.shape
        if self.channels != c:
            self.build(c, x)
        pooled_h = x.mean(3, keepdim=True)                     # N, C, H, 1
        pooled_w = x.mean(2, keepdim=True).transpose(2, 3)     # N, C, W, 1
        y = self.act(self.bn1(self.conv1(torch.cat([pooled_h, pooled_w], dim=2))))
        y_h, y_w = y.split([h, w], dim=2)
        return x * self.conv_w(y_w.transpose(2, 3)).sigmoid() * self.conv_h(y_h).sigmoid()
