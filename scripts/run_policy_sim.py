"""Closed-loop vs open-loop deterrence experiment (simulated nights).

    python scripts/run_policy_sim.py --seeds 20 --hours 8 --pest monkey

Writes ``results/policy_sim.json`` and ``assets/fig_policy_sim.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlinzi.figures import policy_sim_figure  # noqa: E402
from mlinzi.labels import DETERRENCE_BANK  # noqa: E402
from mlinzi.policy import PolicyConfig  # noqa: E402
from mlinzi.sim import SimConfig, run_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--pest", default="monkey", choices=sorted(DETERRENCE_BANK))
    ap.add_argument("--policy", default=None, help="YAML with policy settings")
    ap.add_argument("--out", default="results/policy_sim.json")
    args = ap.parse_args()

    policy_cfg = PolicyConfig()
    if args.policy:
        import yaml

        policy_cfg = PolicyConfig.from_dict(yaml.safe_load(Path(args.policy).read_text(encoding="utf-8")))

    sim_cfg = SimConfig(seeds=args.seeds, night_hours=args.hours)
    results = run_experiment(sim_cfg, policy_cfg, pest=args.pest)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pest": args.pest, "seeds": args.seeds,
                               "night_hours": args.hours, "results": results}, indent=2), encoding="utf-8")
    policy_sim_figure(results, ROOT / "assets" / "fig_policy_sim.png")

    header = f"{'condition':<26}{'damage':>10}{'plays':>8}{'wasted':>8}{'efficacy':>10}{'dmg vs none':>12}"
    print(header)
    print("-" * len(header))
    for k, v in results.items():
        print(f"{k:<26}{v['damage']:>10.1f}{v['plays']:>8.1f}{v['wasted_frac']:>8.3f}"
              f"{v['efficacy']:>10.3f}{v.get('damage_reduction_vs_none', 0.0):>12.3f}")
    print(f"\n-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
