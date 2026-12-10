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
    parser.add_argument("--train-count",type=int,default=30)
    parser.add_argument("--validation-count",type=int,default=6)
    parser.add_argument("--test-count",type=int,default=30)
    parser.add_argument("--train-seed",type=int,default=100)
    parser.add_argument("--validation-seed",type=int,default=500)
    parser.add_argument("--test-seed",type=int,default=1000)
    args = parser.parse_args()
    if not (0<args.train_count<400 and 0<args.validation_count<400 and 0<args.test_count<400):
        parser.error("Split counts must be between 1 and 399 to preserve seed separation")
    intervals=[set(range(seed,seed+count)) for seed,count in [(args.train_seed,args.train_count),(args.validation_seed,args.validation_count),(args.test_seed,args.test_count)]]
    if any(intervals[i] & intervals[j] for i in range(3) for j in range(i)):
        parser.error("Train/validation/test seed intervals must be disjoint")
    root = args.slash_root.resolve()
    if not (root / "experiments/sim_core.py").is_file():
        parser.error("Missing experiments/sim_core.py in --slash-root")
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["SLASH_ROOT"] = str(root)
    import gen_mj_planar_traj as gen

    sim = gen.SlashSim(render=False)
    splits = [("train", args.train_count, args.train_seed), ("validation", args.validation_count, args.validation_seed), ("test", args.test_count, args.test_seed)]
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
