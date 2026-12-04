"""
Download solar system initial data from JPL Horizons into assets/jpl_data_<epoch>.json. The scenarios are
defined in nbody_sim/jpl_data/constants.py (inner-planets, outer-planets, solar-system, solar-system-moons).
Scenarios already in the output file are kept unless they are downloaded again. Needs internet access.

Usage:
    python scripts/fetch_jpl_scenarios.py --epoch 2024-02-01
    python scripts/fetch_jpl_scenarios.py --epoch 2026-03-01 --scenario inner-planets
    python scripts/fetch_jpl_scenarios.py --scenario solar-system-moons --out assets/jpl_data_moons_20240201.json
"""
import argparse
import json
import sys
from pathlib import Path

from nbody_sim.config import ASSETS_DIR
from nbody_sim.jpl_data import SCENARIOS, fetch_scenarios_jpl


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epoch", default="2024-02-01", help="date as YYYY-MM-DD")
    parser.add_argument("--out", default=str(ASSETS_DIR / "jpl_data_{epoch}.json"),
                        help="output file (default: assets/jpl_data_{epoch}.json)")
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    args = parser.parse_args()

    path = Path(args.out.format(epoch=args.epoch.replace("-", "")))
    print(f"Fetching {args.scenario} at {args.epoch} into {path}")
    data = fetch_scenarios_jpl(chosen_scenario=args.scenario, epoch_iso=args.epoch)
    if not data:
        sys.exit("nothing was downloaded")

    existing = json.loads(path.read_text())["scenarios"] if path.exists() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenarios": {**existing, **data}}, indent=2))
    print(f"Saved {', '.join(data)} to {path}")


if __name__ == "__main__":
    main()
