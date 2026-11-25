"""
Write the sparse disk galaxy (200 stars) to assets/galaxy_disk_scenario.json.
The generator itself is nbody_sim.galaxy; larger galaxies are generated when loaded.

Usage: python scripts/generate_galaxy_disk.py
"""
import json

from nbody_sim.config import ASSETS_DIR
from nbody_sim.galaxy import generate_galaxy_disk_scenario

if __name__ == "__main__":
    out_path = ASSETS_DIR / "galaxy_disk_scenario.json"
    data = json.loads(out_path.read_text()) if out_path.exists() else {"scenarios": {}}
    data["scenarios"]["disk-galaxy-sparse"] = generate_galaxy_disk_scenario()
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Saved scenario 'disk-galaxy-sparse' to {out_path}")
