"""Quantised networks for the CIM experiments (W4A4 on every in-memory layer).

- Weights: per-output-channel symmetric scale s_w = max|w| / 7, signed codes in [-8, 7].
  The float target t = w / s_w (before rounding) is kept, because weight remapping
  chooses the stored code from t and the estimated split ratios.
- Activations: unsigned 4-bit codes X in 0..15 with a learned clip alpha (PACT),
  so the activation is X * alpha / 15.
- The first convolution and the classifier stay digital (assumption A7).

A QConv2d computes conv(X, t) digitally unless `sim` is set; then the simulator
(cim/nn_sim.py) receives the integer input codes and returns sum X * t per output.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def round_ste(x):
    return RoundSTE.apply(x)


class QConv2d(nn.Conv2d):
    """Conv with a 4-bit input quantiser (PACT) and 4-bit per-channel weights."""

    def __init__(self, cin, cout, k, stride=1, padding=None, alpha=4.0):
        super().__init__(cin, cout, k, stride=stride,
                         padding=k // 2 if padding is None else padding, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.quant = True
        self.sim = None

    def w_scale(self):
        return self.weight.detach().abs().amax(dim=(1, 2, 3)).clamp_min(1e-8) / 7.0

    def w_target(self):
        """Float weight targets t in code units, (Cout, Cin, k, k)."""
        s = self.w_scale()
        return torch.clamp(self.weight / s[:, None, None, None], -8, 7.49), s

    def x_codes(self, x):
        a = self.alpha.abs() + 1e-3
        y = torch.minimum(F.relu(x), a)
        return round_ste(y / a * 15.0), a

    def forward(self, x):
        if not self.quant:
            return F.conv2d(x, self.weight, None, self.stride, self.padding)
        xc, a = self.x_codes(x)
        t, s = self.w_target()
        scale = (a / 15.0) * s[None, :, None, None]
        if self.sim is not None:
            with torch.no_grad():
                return self.sim(self, xc) * scale
        wq = round_ste(t)
        return F.conv2d(xc, wq, None, self.stride, self.padding) * scale


# ---- MNIST: small CNN ---------------------------------------------------------
class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1, bias=False)     # digital
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = QConv2d(16, 32, 3)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = QConv2d(32, 64, 3)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = QConv2d(64, 64, 3)
        self.bn4 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64, 10)                                 # digital

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), 2)
        x = F.relu(self.bn4(self.conv4(x)))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


# ---- CIFAR-10: ResNet-20 (He et al. 2016, option-A shortcuts) -----------------
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = QConv2d(cin, cout, 3, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = QConv2d(cout, cout, 3)
        self.bn2 = nn.BatchNorm2d(cout)
        self.pad = cout - cin
        self.stride = stride

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        sc = x
        if self.stride != 1 or self.pad:
            sc = F.pad(x[:, :, ::self.stride, ::self.stride],
                       (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))
        return F.relu(out + sc)


class ResNet20(nn.Module):
    def __init__(self, n=3, classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)     # digital
        self.bn1 = nn.BatchNorm2d(16)
        layers, cin = [], 16
        for cout, stride in ((16, 1), (32, 2), (64, 2)):
            for i in range(n):
                layers.append(Block(cin, cout, stride if i == 0 else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, classes)                            # digital

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layers(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def qconvs(model):
    return [m for m in model.modules() if isinstance(m, QConv2d)]


def set_quant(model, on):
    for m in qconvs(model):
        m.quant = on
