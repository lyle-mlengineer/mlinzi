"""Simulated deployment: does the closed loop actually waste fewer playbacks?

Real field trials take a season. To design (not to *prove*) the policy we use an
agent-based simulator of a raiding group with three properties that dominate
field performance and that a static classifier cannot express:

1. **State-dependent vulnerability** - animals only respond while they are
   actually present and raiding, so detection has to precede playback.
2. **Habituation** - the probability of fleeing decays multiplicatively each time
   the *same* stimulus is repeated, and partially recovers over hours.
3. **Return dynamics** - a fleeing group returns after a refractory period with
   some probability, so playback buys time rather than permanent protection.

Every constant is a documented prior from :data:`mlinzi.labels.DETERRENCE_BANK`;
a real deployment refits them online from the closed-loop verification signal.
The simulator is a *design tool*, not evidence of field efficacy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .labels import Stimulus, ladder_for
from .policy import DeterrencePolicy, PolicyConfig


@dataclass
class SimConfig:
    night_hours: float = 8.0
    dt: float = 1.0                      # simulation step (s)
    arrive_rate_per_hour: float = 1.1    # new raid attempts / hour while absent
    raid_duration_s: Tuple[float, float] = (600.0, 2400.0)
    detection_sensitivity: float = 0.85  # per-step detection recall while raiding
    false_positive_rate: float = 0.012   # per-step false-alarm rate while absent
    refractory_s: Tuple[float, float] = (90.0, 420.0)
    habituation_recovery_per_step_frac: float = 0.02  # hourly decay of accumulated uses
    damage_rate: float = 1.0             # crop damage per active second (arbitrary unit)
    timer_interval_s: float = 300.0      # open-loop "play every 5 minutes" baseline
    seeds: int = 20


class PestGroup:
    """One raiding group with per-stimulus habituation memory."""

    def __init__(self, pest: str, rng: np.random.Generator, refractory_s: Tuple[float, float] = (90.0, 420.0)):
        self.pest = pest
        self.rng = rng
        self.refractory_s = refractory_s
        self.active = False
        self.timer = 0.0
        self.uses: Dict[str, int] = {}
        self.fled = 0
        self.arrivals = 0

    def p_flee(self, stim: Stimulus) -> float:
        n = self.uses.get(stim.name, 0)
        return float(np.clip(stim.base_effectiveness * (stim.habituation ** n), 0.02, 0.98))

    def advance(self, dt: float, cfg: SimConfig) -> None:
        self.timer -= dt
        if not self.active and self.timer <= 0:
            if self.rng.random() < 1.0 - np.exp(-cfg.arrive_rate_per_hour * dt / 3600.0):
                self.active = True
                self.arrivals += 1
                self.timer = self.rng.uniform(*cfg.raid_duration_s)
        elif self.active and self.timer <= 0:
            self.active = False
            self.timer = self.rng.uniform(*cfg.refractory_s)

    def hear(self, stim: Stimulus) -> bool:
        """Playback reaches the group: accrue habituation, maybe flee."""
        self.uses[stim.name] = self.uses.get(stim.name, 0) + 1
        if not self.active:
            return False
        if self.rng.random() < self.p_flee(stim):
            self.fled += 1
            self.active = False
            self.timer = self.rng.uniform(*self.refractory_s)
            return True
        return False


@dataclass
class NightResult:
    residual_activity: float
    damage: float
    plays: int
    verified: int
    wasted_plays: int
    efficacy: float
    final_habituation: float
    night_len_s: float


def _sensor(group: PestGroup, cfg: SimConfig, rng: np.random.Generator) -> float:
    """Simulated detector posterior for one step (imperfect by construction)."""
    p = cfg.detection_sensitivity if group.active else cfg.false_positive_rate
    hit = rng.random() < p
    return float(np.clip((0.93 if hit else 0.22) + rng.normal(0.0, 0.05), 0.001, 0.999))


def _ablation_policy(base: PolicyConfig, ablate: Optional[str]) -> PolicyConfig:
    if ablate == "no_verification":
        return replace(base, verification_enabled=False)
    if ablate == "no_schedule":
        return replace(base, scheduling="strongest")
    return base


def run_night(
    mode: str,
    cfg: SimConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    pest: str = "monkey",
    seed: int = 0,
    ablate: Optional[str] = None,
) -> NightResult:
    """Simulate one night.

    ``mode``: ``none`` (no playback), ``timer`` (fixed open-loop schedule),
    ``trigger`` (detection-triggered, strongest stimulus, no verification) or
    ``closed`` (full policy). ``ablate`` selects the ablation of the closed loop.
    """
    cfg = cfg or SimConfig()
    base_policy_cfg = policy_cfg or PolicyConfig()
    rng = np.random.default_rng(seed)
    group = PestGroup(pest, rng, cfg.refractory_s)
    policy = DeterrencePolicy(_ablation_policy(base_policy_cfg, ablate))
    ladder = ladder_for(pest)
    strongest = max(ladder, key=lambda s: s.base_effectiveness)

    n_steps = int(cfg.night_hours * 3600.0 / cfg.dt)
    active_s = 0.0
    damage = 0.0
    plays = wasted = verified = 0
    pending_verify: Optional[Tuple[int, bool]] = None
    next_timer_play = cfg.timer_interval_s

    for step in range(n_steps):
        t = step * cfg.dt
        group.advance(cfg.dt, cfg)
        was_active = group.active
        if group.active:
            active_s += cfg.dt
            damage += cfg.damage_rate * cfg.dt

        score = _sensor(group, cfg, rng)
        hour = (21.0 + t / 3600.0) % 24.0
        chosen: Optional[Stimulus] = None

        if mode == "timer":
            if t >= next_timer_play:
                next_timer_play += cfg.timer_interval_s
                chosen = strongest
        elif mode == "trigger":
            if score >= base_policy_cfg.threshold:
                chosen = strongest
        elif mode == "closed":
            action = policy.observe(
                t=t, scores={pest: score}, snr_db=25.0, hour_of_day=hour, pest=pest
            )
            if action is not None:
                chosen = next(s for s in ladder if s.name == action.stimulus)
                pending_verify = (step, was_active)

        if chosen is not None:
            plays += 1
            if was_active:
                group.hear(chosen)
            else:
                wasted += 1
                group.hear(chosen)          # habituation accrues even when absent

        if pending_verify is not None:
            start_step, started_active = pending_verify
            if (step - start_step) * cfg.dt >= base_policy_cfg.verify_window_s:
                if started_active and not group.active:
                    verified += 1
                pending_verify = None

        # habituation slowly recovers so a group is not permanently scared
        if step and step % int(3600 / cfg.dt) == 0:
            for k in list(group.uses):
                group.uses[k] = max(0, group.uses[k] - 1)

    final_hab = float(np.mean([group.p_flee(s) for s in ladder]))
    return NightResult(
        residual_activity=active_s / (n_steps * cfg.dt),
        damage=damage,
        plays=plays,
        verified=verified,
        wasted_plays=wasted,
        efficacy=verified / plays if plays else 0.0,
        final_habituation=final_hab,
        night_len_s=n_steps * cfg.dt,
    )


def run_experiment(
    cfg: SimConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    pest: str = "monkey",
    modes: Sequence[str] = ("none", "timer", "trigger", "closed"),
    ablations: Sequence[str] = ("no_verification", "no_schedule"),
) -> Dict[str, Dict[str, float]]:
    """Average each mode/ablation over ``cfg.seeds`` simulated nights."""
    cfg = cfg or SimConfig()
    out: Dict[str, Dict[str, float]] = {}
    rows: List[Tuple[str, Optional[str]]] = [(m, None) for m in modes]
    rows += [("closed", a) for a in ablations]

    for mode, ablate in rows:
        key = mode if ablate is None else f"closed-{ablate}"
        results = [
            run_night(mode, cfg, policy_cfg, pest=pest, seed=1000 + s, ablate=ablate)
            for s in range(cfg.seeds)
        ]
        out[key] = {
            "residual_activity": float(np.mean([r.residual_activity for r in results])),
            "residual_activity_std": float(np.std([r.residual_activity for r in results])),
            "damage": float(np.mean([r.damage for r in results])),
            "damage_std": float(np.std([r.damage for r in results])),
            "plays": float(np.mean([r.plays for r in results])),
            "plays_std": float(np.std([r.plays for r in results])),
            "verified": float(np.mean([r.verified for r in results])),
            "wasted_plays": float(np.mean([r.wasted_plays for r in results])),
            "wasted_frac": float(
                np.mean([r.wasted_plays / r.plays if r.plays else 0.0 for r in results])
            ),
            "efficacy": float(np.mean([r.efficacy for r in results])),
            "final_habituation": float(np.mean([r.final_habituation for r in results])),
        }

    base = out.get("none", {}).get("damage")
    if base:
        for v in out.values():
            v["damage_reduction_vs_none"] = 1.0 - v["damage"] / base
    return out
