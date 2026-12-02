"""
Download solar system initial data from JPL Horizons and write assets/jpl_data_<epoch>.json with three
scenarios: inner-planets (Sun, Mercury, Venus, Earth, Moon, Mars), outer-planets (Sun, Jupiter, Saturn,
Uranus, Neptune) and solar-system (all of them). Needs internet access (astroquery).

Usage:
    python scripts/fetch_jpl_scenarios.py --epoch 2024-02-01
    python scripts/fetch_jpl_scenarios.py --epoch 2026-03-01 --scenario inner-planets
"""

import argparse
import json
from pathlib import Path

from nbody_sim.config import ASSETS_DIR
from nbody_sim.jpl_data import fetch_scenarios_jpl


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--epoch", type=str, default="2024-02-01", help="Epoch for retrieving data as: 'YYYY-MM-DD'")
    parser.add_argument("--out", default=str(ASSETS_DIR / 'jpl_data_{epoch}.json'), help='Output file (default: assets/jpl_data_{epoch}.json)')
    parser.add_argument("--scenario", choices=["inner-planets", "outer-planets", "solar-system", "solar-system-moons", "all"], default="all", help="Fetch data only for a specific scenario (default: all)")
    args = parser.parse_args()

    output_path = Path(args.out.format(epoch=args.epoch.replace("-", "")))
    
    print("\n" + "="*70)
    print("FETCHING DATA")
    print("="*70)
    print(f"Epoch: {args.epoch}")
    print(f"Output file: {str(output_path)}")
    print("="*70)

    try:
        data = fetch_scenarios_jpl(chosen_scenario=args.scenario, epoch_iso=args.epoch)
    except ImportError as e:
        print(f"\n  ERROR: {e}")
        print("  Please install required packages:")
        print("    pip install astroquery astropy")
        return
    except Exception as e:
        print(f"\n  ERROR: Failed to fetch JPL data: {e}")
        print("  Make sure you have internet connection and valid JPL Horizons access.")
        return

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump({"scenarios": data}, f, indent=2)

            print(f"\n\n{'='*70}")
            print(f"DATA FETCHED AND SAVED SUCCESSFULLY TO {str(output_path)}")
            print("="*70)
    except Exception as e:
        print(f"\n  ERROR: Failed to save data: {e}")
        return

if __name__ == "__main__":
    main()
