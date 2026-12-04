"""Run the simulated agent on every predefined scenario (or one) and print / save the results.

    python scripts/run_agent_simulation.py                       # all scenarios, summary table
    python scripts/run_agent_simulation.py --scenario S8_new_information --trace
    python scripts/run_agent_simulation.py --save results/agent_simulation/scenario_results.json

All cases are SIMULATED. The score is a simulation performance measure for agent behaviour, not clinical accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import SCENARIOS, SimulationConfig, load_scenario, run_case  # noqa: E402
from src.agent.config import AgentConfig, EnvironmentConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS))
    ap.add_argument("--trace", action="store_true", help="print the full perceive-decide-act timeline")
    ap.add_argument("--max-cycles", type=int, default=12)
    ap.add_argument("--response-delay", type=int, default=1)
    ap.add_argument("--rule-out-mode", default="validated_operating_point", choices=["validated_operating_point", "argmax_only"])
    ap.add_argument("--save", help="write a JSON summary to this path")
    a = ap.parse_args()

    cfg = SimulationConfig(max_cycles=a.max_cycles, environment=EnvironmentConfig(response_delay=a.response_delay),
                           agent=AgentConfig(rule_out_mode=a.rule_out_mode))
    rows = []
    for sid in [a.scenario] if a.scenario else list(SCENARIOS):
        r = run_case(load_scenario(sid), cfg)
        p = r["performance"]
        rows.append({"scenario": sid, "cycles": r["cycles"], "actions": [x.split("(")[0] for x in r["actions"]],
                     "final_disposition": p["final_disposition"], "expected": SCENARIOS[sid].get("expected_disposition"),
                     "score": p["total"], "safety_respected": p["safety_respected"], "violations": p["safety_violations"],
                     "termination": r["termination_reason"]})
        if a.trace:
            print(f"\n=== {SCENARIOS[sid]['title']} (SIMULATED) ===")
            for t in r["timeline"]:
                print(f"[cycle {t['cycle']}] PERCEPT: {t['percept']}\n          GOAL: {t['goal']}\n"
                      f"          ACTION: {t['action']}\n          ENV: {t['environment_response']}")
    print(f"\n{'scenario':24s} {'cyc':>3s}  {'disposition':24s} {'expected':24s} {'score':>6s}  safety  actions")
    for r in rows:
        print(f"{r['scenario']:24s} {r['cycles']:3d}  {str(r['final_disposition']):24s} {str(r['expected']):24s} "
              f"{r['score']:6.1f}  {'ok' if r['safety_respected'] else 'VIOL'}    {' > '.join(r['actions'])}")
    if a.save:
        out = Path(a.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"note": "SIMULATED scenarios; simulation performance measure, not clinical accuracy.",
                                   "config": cfg.to_dict(), "results": rows}, indent=2))
        print(f"saved {out}")


if __name__ == "__main__":
    main()
