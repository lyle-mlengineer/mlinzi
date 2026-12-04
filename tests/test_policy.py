import numpy as np

from mlinzi.labels import DETERRENCE_BANK, ladder_for
from mlinzi.policy import DeterrencePolicy, PolicyConfig


def test_needs_confirmation_frames():
    pol = DeterrencePolicy(PolicyConfig(threshold=0.5, confirm_frames=3, enforce_safety=False, cooldown_s=0.0))
    assert pol.observe(0.0, {"monkey": 0.9}) is None
    assert pol.observe(0.1, {"monkey": 0.9}) is None
    act = pol.observe(0.2, {"monkey": 0.9})
    assert act is not None and act.pest == "monkey"


def test_streak_resets_on_low_score():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=3, enforce_safety=False))
    pol.observe(0.0, {"monkey": 0.9})
    pol.observe(0.1, {"monkey": 0.9})
    pol.observe(0.2, {"monkey": 0.1})
    assert pol.observe(0.3, {"monkey": 0.9}) is None


def test_cooldown_suppresses_repeat_playback():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=30.0))
    assert pol.observe(0.0, {"monkey": 0.9}) is not None
    for t in np.arange(0.1, 20.0, 0.1):
        assert pol.observe(float(t), {"monkey": 0.9}) is None
    assert pol.observe(31.0, {"monkey": 0.9}) is not None


def test_snr_gate_blocks_playback():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0, min_snr_db=6.0))
    assert pol.observe(0.0, {"monkey": 0.9}, snr_db=1.0) is None
    assert pol.suppressed_reasons.get("snr_gate") == 1
    assert pol.observe(0.1, {"monkey": 0.9}, snr_db=20.0) is not None


def test_quiet_hours_gate():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0, quiet_hours_enabled=True,
                                        quiet_hours=(23.0, 6.0)))
    assert pol.observe(0.0, {"monkey": 0.9}, hour_of_day=2.0) is None
    assert pol.suppressed_reasons.get("quiet_hours") == 1
    assert pol.observe(0.1, {"monkey": 0.9}, hour_of_day=12.0) is not None


def test_hourly_cap_is_enforced():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0, max_plays_per_hour=3,
                                        verify_window_s=0.1))
    plays = 0
    for i in range(40):
        if pol.observe(float(i), {"monkey": 0.95}) is not None:
            plays += 1
    assert plays == 3
    assert pol.suppressed_reasons.get("hour_cap", 0) >= 1


def test_verification_success_deescalates_and_loosens():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0, verify_window_s=1.0,
                                        verify_drop=0.5, deescalate_after_successes=2,
                                        escalate_after_failures=1))
    # a successful deterrence: high score, then the animal leaves (low score)
    pol.observe(0.0, {"monkey": 0.95})
    pol.observe(1.5, {"monkey": 0.05})
    assert pol.episodes and pol.episodes[0].verified


def test_failed_verification_escalates_tier():
    cfg = PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=1.0, verify_window_s=1.0, verify_drop=0.5,
                       escalate_after_failures=1, deescalate_after_successes=2)
    pol = DeterrencePolicy(cfg)
    pol.observe(0.0, {"monkey": 0.95})
    pol.observe(1.2, {"monkey": 0.95})       # still there -> failure -> escalate to tier 2
    assert pol._tier.get("monkey", 1) == 2


def test_stimulus_choice_avoids_repeating_the_same_sound():
    cfg = PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0, verify_window_s=0.1)
    pol = DeterrencePolicy(cfg)
    used = []
    for i in range(6):
        act = pol.observe(float(i), {"monkey": 0.95})
        if act:
            used.append(act.stimulus)
    assert len(set(used)) >= 2, f"policy repeated a single stimulus: {used}"


def test_ladder_is_ordered_and_nonempty():
    for pest in DETERRENCE_BANK:
        ladder = ladder_for(pest)
        assert ladder, pest
        assert [s.tier for s in ladder] == sorted(s.tier for s in ladder)
    assert ladder_for("unknown_pest")  # falls back to the default ladder


def test_summary_shape():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, enforce_safety=False, cooldown_s=0.0))
    pol.observe(0.0, {"monkey": 0.9})
    summary = pol.summary()
    assert summary["actions"] == 1 and "efficacy" in summary


def test_safety_limits_are_enforced_by_default():
    pol = DeterrencePolicy(PolicyConfig(confirm_frames=1, max_plays_per_hour=999,
                                        max_plays_per_night=9999))
    assert pol.cfg.confirm_frames >= 2
    assert pol.cfg.max_plays_per_hour <= 12
    assert pol.cfg.max_plays_per_night <= 60
