""" 3 different solar system simulation scenarios with real JPL Horizon data.

This script:
1. Fetches real solar system data from JPL Horizon for Feb 1, 2024
2. Creates 3 different scenarios:
   - Scenario 1: Inner Solar System (Sun, Mercury, Venus, Earth, Moon, Mars)
   - Scenario 2: Outer Solar System (Sun, Jupiter, Saturn, Uranus, Neptune)
   - Scenario 3: Complete Solar System (All planets and Moon)

Before running, ensure these pacakges are installed:
    pip install astroquery astropy numpy matplotlib

Usage:
  python scripts/fetch_jpl_scenarios.py --steps 500 --dt 100 --G 1.0 --epoch "2024-02-01"
"""

import argparse
from pathlib import Path
import json
from nbody_sim.config import ASSETS_DIR
from nbody_sim.jpl_data import fetch_scenarios_jpl

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--epoch", type=str, default="2024-02-01", help="Epoch for retrieving data as: 'YYYY-MM-DD'")
    parser.add_argument("--out", default=str(ASSETS_DIR / 'jpl_data_{epoch}.json'), help='Output file (default: assets/jpl_data_{epoch}.json)')
    parser.add_argument("--scenario", choices=["inner_solar_system", "outer_solar_system", "complete_solar_system", "all"], default="all", help="Fetch data only for a specific scenario (default: all)")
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
