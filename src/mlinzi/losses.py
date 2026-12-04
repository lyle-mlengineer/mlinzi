"""Losses: multi-label BCE, asymmetric focal loss and multi-label distillation."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_target_bce(logits: torch.Tensor, targets: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """BCE against soft targets, with symmetric label smoothing on hard [0,1] labels."""
    if eps > 0:
        targets = targets * (1 - eps) + 0.5 * eps
    return F.binary_cross_entropy_with_logits(logits, targets)


class AsymmetricLoss(nn.Module):
    """ASL (Ben-Baruch et al., 2021) for the negative-dominant pest labels.

    A minute of field audio contains hundreds of windows without a monkey but
    only a handful with one, so easy negatives must be down-weighted.
    """

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        los_pos = targets * torch.log(xs_pos.clamp_min(1e-8))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp_min(1e-8))
        with torch.no_grad():
            w_pos = torch.pow(1 - xs_pos, self.gamma_pos)
            w_neg = torch.pow(xs_pos, self.gamma_neg)
        loss = -(los_pos * w_pos + los_neg * w_neg)
        return loss.mean()


def multi_label_kd(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Bernoulli-KL distillation scaled by T^2 (Lopez-Paz et al., 2015 style).

    Each class is treated as an independent Bernoulli event, which matches the
    multi-label bioacoustic head; the T^2 factor keeps the gradient magnitude
    comparable to the hard-target term when T > 1.
    """
    t = temperature
    p_s = torch.sigmoid(student_logits / t).clamp(1e-6, 1 - 1e-6)
    p_t = torch.sigmoid(teacher_logits / t).clamp(1e-6, 1 - 1e-6)
    kl = p_t * (torch.log(p_t) - torch.log(p_s)) + (1 - p_t) * (torch.log1p(-p_t) - torch.log1p(-p_s))
    return kl.mean() * (t * t)


class MlinziLoss(nn.Module):
    """Total objective: hard targets + distillation + auxiliary SNR head."""

    def __init__(
        self,
        focal_gamma: float = 0.0,
        label_smoothing: float = 0.05,
        kd_weight: float = 0.0,
        kd_temperature: float = 2.0,
        aux_weight: float = 0.1,
    ):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.kd_weight = kd_weight
        self.kd_temperature = kd_temperature
        self.aux_weight = aux_weight
        self.asl = AsymmetricLoss(gamma_neg=focal_gamma) if focal_gamma > 0 else None

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        aux_targets: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]
        if self.asl is not None:
            main = self.asl(logits, targets)
        else:
            main = soft_target_bce(logits, targets, self.label_smoothing)

        kd = torch.zeros((), device=logits.device)
        if teacher_logits is not None and self.kd_weight > 0:
            kd = multi_label_kd(logits, teacher_logits, self.kd_temperature)

        aux = torch.zeros((), device=logits.device)
        if aux_targets is not None and self.aux_weight > 0:
            aux = F.cross_entropy(outputs["aux_logits"], aux_targets)

        total = main + self.kd_weight * kd + self.aux_weight * aux
        return {"loss": total, "bce": main.detach(), "kd": kd.detach(), "aux": aux.detach()}
