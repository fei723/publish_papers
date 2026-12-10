"""Generate separate train/validation/test splits with the Slash MuJoCo simulator."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slash-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.slash_root.resolve()
    if not (root / "experiments/sim_core.py").is_file():
        parser.error("Missing experiments/sim_core.py in --slash-root")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["SLASH_ROOT"] = str(root)
    import gen_mj_planar_traj as gen

    sim = gen.SlashSim(render=False)
    splits = [("train", 30, 100), ("validation", 6, 500), ("test", 3, 900)]
    for name, count, seed in splits:
        data = gen.gen_set(sim, count, int(gen.T_TRAJ / gen.DT), seed, name)
        np.savez(args.output / f"planar_{name}.npz", **data)
    metadata = dict(
        source="MuJoCo SlashSim",
        slash_root=str(root),
        dt=gen.DT,
        duration=gen.T_TRAJ,
        splits={
            name: dict(count=count, seed_start=seed) for name, count, seed in splits
        },
    )
    (args.output / "generation.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
