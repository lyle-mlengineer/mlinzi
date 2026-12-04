"""MlinziNet: a depthwise-separable CNN with attentive statistics pooling.

The family is deliberately small: it has to run in real time on a Raspberry Pi
4/5 or an ARM Cortex-A + Ethos-U55 microNPU while the microphone is always on.
A larger sibling of the same architecture (``mlinzi_l``) is used as the
distillation teacher, so the student and teacher share a feature geometry and
only differ in width/depth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class ConvNormAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 1, groups: int = 1):
        padding = (kernel - 1) // 2
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(c_out),
            nn.Hardswish(inplace=True),
        )


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3), keepdim=True)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class InvertedResidual(nn.Module):
    """MobileNetV2/V3-style block with optional squeeze-excitation and residual."""

    def __init__(self, c_in: int, c_out: int, expand: int = 4, stride: int | Tuple[int, int] = 1,
                 se: bool = True):
        super().__init__()
        hidden = c_in * expand
        stride_t = stride if isinstance(stride, int) else stride
        self.use_res = (stride == 1 or stride == (1, 1)) and c_in == c_out
        layers: List[nn.Module] = []
        if expand != 1:
            layers.append(ConvNormAct(c_in, hidden, 1))
        layers.append(ConvNormAct(hidden, hidden, 3, stride_t, groups=hidden))
        if se:
            layers.append(SqueezeExcite(hidden))
        layers.append(nn.Conv2d(hidden, c_out, 1, bias=False))
        layers.append(nn.BatchNorm2d(c_out))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class AttentiveStatisticsPooling(nn.Module):
    """Attention-weighted mean+std over time after a frequency collapse.

    Mean and standard deviation together keep the "how long / how dense was the
    call" information that a plain mean pool throws away - important when a
    single monkey alarm call is only a few hundred milliseconds long.
    """

    def __init__(self, channels: int, attn_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, attn_dim, 1),
            nn.Tanh(),
            nn.Conv1d(attn_dim, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) -> collapse frequency with mean+max, keep time
        x = x.mean(dim=2)                                   # (B, C, T)
        w = torch.softmax(self.attn(x), dim=-1)             # (B, C, T)
        mu = (w * x).sum(dim=-1)                            # (B, C)
        var = (w * x.pow(2)).sum(dim=-1) - mu.pow(2)
        sd = var.clamp_min(1e-5).sqrt()
        return torch.cat([mu, sd], dim=-1)                  # (B, 2C)


@dataclass
class MlinziConfig:
    widths: Tuple[int, ...] = (16, 24, 32, 64, 96)
    depths: Tuple[int, ...] = (1, 2, 2, 2, 1)
    expand: int = 4
    embed_dim: int = 192
    dropout: float = 0.15
    n_classes: int = 14
    aux_classes: int = 4          # SNR bin head
    name: str = "mlinzi_s"
    #: stages from this index on downsample time only (freq resolution is what
    #: separates insect/bird bands, so we stop halving it early)
    time_only_stride_from: int = 2
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MlinziConfig":
        d = dict(d or {})
        known = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.widths = tuple(cfg.widths)
        cfg.depths = tuple(cfg.depths)
        cfg.extra = {k: v for k, v in d.items() if k not in known}
        return cfg


PRESETS: Dict[str, MlinziConfig] = {
    # ~0.35 M params / ~45 MMACs per 1 s window: microcontroller class
    "mlinzi_xs": MlinziConfig(widths=(16, 24, 32, 48, 64), depths=(1, 1, 2, 2, 1),
                              embed_dim=128, dropout=0.10, name="mlinzi_xs"),
    # default edge model
    "mlinzi_s": MlinziConfig(widths=(16, 24, 32, 64, 96), depths=(1, 2, 2, 2, 1),
                             embed_dim=192, dropout=0.15, name="mlinzi_s"),
    # gateway/edge-server model
    "mlinzi_m": MlinziConfig(widths=(24, 32, 48, 96, 160), depths=(1, 2, 3, 3, 2),
                             embed_dim=384, dropout=0.20, name="mlinzi_m"),
    # distillation teacher (same topology, CNN14-class compute)
    "mlinzi_l": MlinziConfig(widths=(64, 128, 192, 256, 384), depths=(2, 3, 4, 4, 3),
                             expand=4, embed_dim=768, dropout=0.30, name="mlinzi_l"),
}


class MlinziNet(nn.Module):
    def __init__(self, cfg: MlinziConfig):
        super().__init__()
        self.cfg = cfg
        w = cfg.widths
        self.stem = nn.Sequential(
            ConvNormAct(1, w[0], 3, stride=2),
            ConvNormAct(w[0], w[0], 3, stride=1),
        )
        stages: List[nn.Module] = []
        c_in = w[0]
        for si, (c_out, depth) in enumerate(zip(w, cfg.depths)):
            for bi in range(depth):
                if bi == 0 and si > 0:
                    stride = (2, 1) if si >= cfg.time_only_stride_from else (2, 2)
                else:
                    stride = (1, 1)
                stages.append(InvertedResidual(c_in, c_out, cfg.expand, stride, se=True))
                c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.head_conv = ConvNormAct(c_in, cfg.embed_dim, 1)
        self.pool = AttentiveStatisticsPooling(cfg.embed_dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.fc = nn.Sequential(
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
            nn.Hardswish(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.classifier = nn.Linear(cfg.embed_dim, cfg.n_classes)
        self.aux_classifier = nn.Linear(cfg.embed_dim, cfg.aux_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def embed(self, spec: torch.Tensor) -> torch.Tensor:
        """log-mel (B, n_mels, T) or (B, 1, n_mels, T) -> embedding (B, embed_dim)."""
        if spec.dim() == 3:
            spec = spec.unsqueeze(1)
        x = self.head_conv(self.stages(self.stem(spec)))
        pooled = self.pool(x)
        return self.fc(self.drop(pooled))

    def forward(self, spec: torch.Tensor) -> dict:
        z = self.embed(spec)
        return {"logits": self.classifier(z), "aux_logits": self.aux_classifier(z), "embedding": z}

    @torch.no_grad()
    def predict_proba(self, spec: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(spec)["logits"])


def build_model(name_or_cfg: str | MlinziConfig | dict, n_classes: int = 14, aux_classes: int = 4) -> MlinziNet:
    if isinstance(name_or_cfg, MlinziConfig):
        cfg = name_or_cfg
    elif isinstance(name_or_cfg, dict):
        preset = name_or_cfg.get("name") or name_or_cfg.get("preset") or "mlinzi_s"
        base = PRESETS.get(preset, PRESETS["mlinzi_s"])
        merged = {**base.__dict__, **name_or_cfg}
        cfg = MlinziConfig.from_dict(merged)
    else:
        cfg = PRESETS.get(name_or_cfg, PRESETS["mlinzi_s"])
    cfg.n_classes = n_classes
    cfg.aux_classes = aux_classes
    return MlinziNet(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def estimate_macs(model: MlinziNet, n_mels: int = 64, frames: int = 100) -> float:
    """Rough multiply-accumulate count for one forward pass (conv + linear only)."""
    macs = 0
    x = torch.zeros(1, 1, n_mels, frames)
    handles = []

    def conv_hook(m: nn.Conv2d, inp, out):
        nonlocal macs
        k = m.kernel_size[0] * m.kernel_size[1]
        macs += out.shape[1] * out.shape[2] * out.shape[3] * (m.in_channels // m.groups) * k

    def lin_hook(m: nn.Linear, inp, out):
        nonlocal macs
        macs += m.in_features * m.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(lin_hook))
    model.eval()
    model(x)
    for h in handles:
        h.remove()
    return macs


class EMA:
    """Exponential moving average of model weights (kept in fp32).

    With a *warm-up* schedule: on a 300-clip corpus there are only a handful of
    steps per epoch, and a fixed decay of 0.999 would leave the average stuck at
    the initialisation for the whole run. ``decay_t = min(decay, (1+t)/(10+t))``
    is the standard fix (used by timm/diffusers).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup_steps: int = 0):
        self.decay = decay
        self.t = 0
        self.warmup_steps = warmup_steps
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.backup: Dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module) -> None:
        self.t += 1
        d = min(self.decay, (1 + self.t) / (10 + self.t))
        if self.warmup_steps and self.t < self.warmup_steps:
            d = min(d, (1 + self.t) / (10 + self.t))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)

    def store(self, model: nn.Module) -> None:
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict({**model.state_dict(), **self.shadow}, strict=False)

    def restore(self, model: nn.Module) -> None:
        model.load_state_dict({**model.state_dict(), **self.backup}, strict=False)
