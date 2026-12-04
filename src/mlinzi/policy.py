"""The closed-loop deterrence policy: listen -> decide -> act -> verify.

This is the part that turns a classifier into a product. Design constraints came
from field-deployment realities:

* **Never act on a single window.** A pest call must persist for
  ``confirm_frames`` windows above threshold, otherwise a door slam triggers a
  leopard growl.
* **Verify the action.** After playback the device keeps listening for
  ``verify_window_s``; the action is only counted as effective if pest activity
  drops. This is what makes the system auditable and lets the habituation model
  be refit from real data.
* **Fight habituation.** Animals learn. The stimulus ladder (§5 of the paper)
  escalates tiers only after repeated failures, and the scheduler prefers the
  least-recently-used effective stimulus within a tier.
* **Hard safety caps.** Rate limits, quiet hours, SNR gate and a per-night budget
  are enforced in one place so a tuning error cannot produce a device that
  howls all night.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .labels import CLASS_NAMES, SAFETY_LIMITS, Stimulus, ladder_for


@dataclass
class PolicyConfig:
    threshold: float = 0.55
    confirm_frames: int = 3
    cooldown_s: float = 20.0          # per-pest cooldown after a play
    verify_window_s: float = 8.0
    verify_drop: float = 0.5          # relative score drop that counts as "fled"
    min_snr_db: float = 3.0
    quiet_hours: Tuple[float, float] = (23.0, 6.0)
    quiet_hours_enabled: bool = False  # off by default: pests are nocturnal
    max_plays_per_hour: int = 12
    max_plays_per_night: int = 60
    escalate_after_failures: int = 2
    deescalate_after_successes: int = 3
    verification_enabled: bool = True    # ablation switch
    enforce_safety: bool = True          # clamp to SAFETY_LIMITS (never disable in the field)
    scheduling: str = "least_used"       # "least_used" | "strongest"
    frame_seconds: float = 0.1
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "PolicyConfig":
        d = dict(d or {})
        known = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in d.items() if k in known})
        cfg.quiet_hours = tuple(cfg.quiet_hours)  # type: ignore[assignment]
        cfg.extra = {k: v for k, v in d.items() if k not in known}
        return cfg


@dataclass
class Action:
    t: float                 # seconds since session start
    pest: str
    stimulus: str
    tier: int
    score: float
    reason: str = ""
    hour_of_day: float = 21.0


@dataclass
class Episode:
    """One detect -> play -> verify cycle."""

    pest: str
    start_t: float
    stimulus: str
    tier: int
    verified: bool = False
    score_before: float = 0.0
    score_after: float = 0.0


class DeterrencePolicy:
    """Streaming policy. Feed one frame of pest scores at a time."""

    def __init__(self, cfg: PolicyConfig | None = None):
        self.cfg = cfg or PolicyConfig()
        if self.cfg.enforce_safety:
            self.cfg.confirm_frames = max(
                self.cfg.confirm_frames, SAFETY_LIMITS["min_confirmation_frames"]
            )
            self.cfg.max_plays_per_hour = min(
                self.cfg.max_plays_per_hour, SAFETY_LIMITS["max_plays_per_hour"]
            )
            self.cfg.max_plays_per_night = min(
                self.cfg.max_plays_per_night, SAFETY_LIMITS["max_plays_per_night"]
            )
        self._streak: Dict[str, int] = {}
        self._last_play: Dict[str, float] = {}
        self._tier: Dict[str, int] = {}
        self._failures: Dict[str, int] = {}
        self._successes: Dict[str, int] = {}
        self._uses: Dict[Tuple[str, str], int] = {}
        self._last_used: Dict[Tuple[str, str], float] = {}
        self._play_times: List[float] = []
        self._verify: Optional[Dict[str, float]] = None
        self._score_hist: Dict[str, List[float]] = {}
        self.actions: List[Action] = []
        self.episodes: List[Episode] = []
        self.suppressed_actions = 0
        self.suppressed_reasons: Dict[str, int] = {}
        self._night_plays = 0

    # ------------------------------------------------------------------ #
    def _gate_reason(self, t: float, snr_db: float, hour: float, pest: str) -> Optional[str]:  # noqa: D401
        cfg = self.cfg
        if snr_db < max(cfg.min_snr_db, SAFETY_LIMITS["min_snr_db"]):
            return "snr_gate"
        if cfg.quiet_hours_enabled:
            lo, hi = cfg.quiet_hours
            inside = (lo <= hour or hour < hi) if lo > hi else (lo <= hour < hi)
            if inside:
                return "quiet_hours"
        hour_plays = sum(1 for p in self._play_times if t - p <= 3600.0)
        if hour_plays >= min(cfg.max_plays_per_hour, SAFETY_LIMITS["max_plays_per_hour"]):
            return "hour_cap"
        if len(self._play_times) >= min(cfg.max_plays_per_night, SAFETY_LIMITS["max_plays_per_night"]):
            return "night_cap"
        last = self._last_play.get(pest)
        if last is not None and t - last < cfg.cooldown_s:
            return "cooldown"
        return None

    def _choose_stimulus(self, pest: str, t: float) -> Tuple[Stimulus, int]:
        """Anti-habituation choice: lowest tier that has not been over-used."""
        ladder = ladder_for(pest)
        tier = self._tier.get(pest, 1)
        candidates = [s for s in ladder if s.tier <= tier] or ladder[:1]
        if self.cfg.scheduling == "strongest":
            return max(candidates, key=lambda s: s.base_effectiveness), tier
        # prefer the least recently used stimulus, then the higher prior efficacy
        def key(s: Stimulus) -> Tuple[int, float]:
            uses = self._uses.get((pest, s.name), 0)
            last = self._last_used.get((pest, s.name), -1e9)
            return (uses, last)

        return sorted(candidates, key=key)[0], tier

    # ------------------------------------------------------------------ #
    def observe(
        self,
        t: float,
        scores: Dict[str, float] | Sequence[float] | float,
        snr_db: float = 20.0,
        hour_of_day: float = 21.0,
        pest: Optional[str] = None,
    ) -> Optional[Action]:
        """One frame. Returns an :class:`Action` if playback should start now."""
        cfg = self.cfg
        if isinstance(scores, dict):
            top_pest = pest or max(scores, key=scores.get)
            score = float(scores[top_pest])
        elif isinstance(scores, (int, float)):
            top_pest = pest or "monkey"
            score = float(scores)
        else:
            arr = [float(x) for x in scores]
            top_pest = pest or CLASS_NAMES[int(max(range(len(arr)), key=lambda i: arr[i]))]
            score = max(arr)

        # --- verification bookkeeping ---------------------------------- #
        if self._verify is not None and t >= self._verify["until"] and self.cfg.verification_enabled:
            eps = self.episodes[-1] if self.episodes else None
            if eps is not None:
                recent = list(self._score_hist.get(top_pest, []))
                after = min(recent[-3:] + [score])
                eps.score_after = after
                drop = (eps.score_before - after) / max(eps.score_before, 1e-6)
                eps.verified = drop >= cfg.verify_drop
                if eps.verified:
                    self._successes[top_pest] = self._successes.get(top_pest, 0) + 1
                    self._failures[top_pest] = 0
                    if self._successes[top_pest] >= cfg.deescalate_after_successes:
                        self._tier[top_pest] = max(1, self._tier.get(top_pest, 1) - 1)
                        self._successes[top_pest] = 0
                else:
                    self._failures[top_pest] = self._failures.get(top_pest, 0) + 1
                    self._successes[top_pest] = 0
                    if self._failures[top_pest] >= cfg.escalate_after_failures:
                        self._tier[top_pest] = min(self._tier.get(top_pest, 1) + 1, 3)
                        self._failures[top_pest] = 0
            self._verify = None

        self._score_hist.setdefault(top_pest, []).append(score)

        if score >= cfg.threshold:
            self._streak[top_pest] = self._streak.get(top_pest, 0) + 1
        else:
            self._streak[top_pest] = 0

        if self._streak.get(top_pest, 0) < cfg.confirm_frames:
            return None

        reason = self._gate_reason(t, snr_db, hour_of_day, top_pest)
        if reason is not None:
            self.suppressed_actions += 1
            self.suppressed_reasons[reason] = self.suppressed_reasons.get(reason, 0) + 1
            return None

        stimulus, tier = self._choose_stimulus(top_pest, t)
        action = Action(t=t, pest=top_pest, stimulus=stimulus.name, tier=tier,
                        score=score, reason="confirmed", hour_of_day=hour_of_day)
        self.actions.append(action)
        self._play_times.append(t)
        self._last_play[top_pest] = t
        self._uses[(top_pest, stimulus.name)] = self._uses.get((top_pest, stimulus.name), 0) + 1
        self._last_used[(top_pest, stimulus.name)] = t
        self._streak[top_pest] = 0
        self.episodes.append(Episode(pest=top_pest, start_t=t, stimulus=stimulus.name,
                                     tier=tier, score_before=score))
        self._verify = {"until": t + cfg.verify_window_s, "pest": top_pest}
        return action

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        verified = sum(1 for e in self.episodes if e.verified)
        return {
            "actions": len(self.actions),
            "episodes": len(self.episodes),
            "verified": verified,
            "efficacy": verified / max(len(self.episodes), 1),
            "suppressed_actions": self.suppressed_actions,
            "suppressed_reasons": dict(self.suppressed_reasons),
            "stimulus_usage": {f"{p}/{s}": c for (p, s), c in self._uses.items()},
        }
