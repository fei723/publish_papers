"""Train/evaluate isolated window ablations on independent MuJoCo trajectories.

Run from any directory. Existing experiment weights/figures are never overwritten.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import window_imm as wi


def load_split(path):
    with np.load(path) as data:
        result = []
        for i in range(len(data["base_x"])):
            time_axis = data["t"][i]
            stride = round(wi.DT / float(np.median(np.diff(time_axis))))
            if stride < 1 or not np.isclose(
                stride * np.median(np.diff(time_axis)), wi.DT
            ):
                raise ValueError("Sampling period incompatible with 10 Hz")
            xy = np.column_stack(
                [data["base_x"][i, ::stride], data["base_y"][i, ::stride]]
            )
            velocity = np.vstack([np.zeros(2), np.diff(xy, axis=0) / wi.DT])
            x = np.column_stack([xy[:, 0], velocity[:, 0], xy[:, 1], velocity[:, 1]])
            seg = data["seg"][i, ::stride].astype(int)
            if not np.isfinite(x).all() or not np.isin(seg, [0, 1, 2, 3]).all():
                raise ValueError("Invalid trajectory")
            result.append((x, seg))
        return result


def evaluate(trajectories, bundles, q_nom, trials):
    records = []
    examples = {}
    for ti, (x, seg) in enumerate(trajectories):
        for mc in range(trials):
            rng = np.random.default_rng(9000 + ti * 100 + mc)
            y = x[:, [0, 2]] + rng.normal(0, 0.02, (len(x), 2))
            # Draw once, share across all methods for paired comparisons.
            p = rng.dirichlet(np.ones(4), size=4)
            qw = q_nom * 10 ** rng.uniform(-1, 1)
            rw = np.eye(2) * 0.02**2 * 10 ** rng.uniform(-1, 1)
            methods = {
                "Origin": None,
                "IMM_nominal": None,
                "IMM_mismatch": None,
                **bundles,
            }
            for name, bundle in methods.items():
                start = time.perf_counter()
                try:
                    if name == "Origin":
                        estimate = x.copy()
                        estimate[:, [0, 2]] = y
                        probability = None
                    else:
                        estimate, probability, _, _ = wi.filter_imm(
                            y,
                            qw if name == "IMM_mismatch" else q_nom,
                            bundle,
                            transition=p if name == "IMM_mismatch" else None,
                            r=rw if name == "IMM_mismatch" else None,
                        )
                    errors = np.linalg.norm(estimate[:, [0, 2]] - x[:, [0, 2]], axis=1)
                    if not np.isfinite(errors).all() or errors.max() > 100:
                        raise FloatingPointError("Diverged beyond 100 m")
                    # Exclude identical two-observation initialization from every metric.
                    row = dict(
                        method=name,
                        trajectory=ti,
                        noise_trial=mc,
                        rmse_cm=float(np.sqrt(np.mean(errors[2:] ** 2)) * 100),
                        peak_cm=float(errors[2:].max() * 100),
                        milliseconds_per_step=(time.perf_counter() - start)
                        * 1000
                        / (len(x) - 2),
                        failed=False,
                    )
                    if probability is not None:
                        pred = probability.argmax(1)
                        truth = wi.SEG_TO_MODEL[seg]
                        row["mode_accuracy"] = float(np.mean(pred[2:] == truth[2:]))
                        changes = np.flatnonzero(np.diff(seg) != 0) + 1
                        delay = []
                        misses = 0
                        for ci, k in enumerate(changes):
                            end = changes[ci + 1] if ci + 1 < len(changes) else len(seg)
                            # First three consecutive correct mode decisions in the new segment.
                            found = next(
                                (
                                    j
                                    for j in range(max(k, 2), end - 2)
                                    if np.all(pred[j : j + 3] == truth[k])
                                ),
                                None,
                            )
                            if found is None:
                                misses += 1
                            else:
                                delay.append((found - k) * wi.DT)
                        row["switch_delay_s"] = float(np.mean(delay)) if delay else None
                        row["switch_miss_fraction"] = (
                            misses / len(changes) if len(changes) else 0.0
                        )
                    if ti == 0 and mc == 0:
                        examples[name] = dict(
                            estimate=estimate.tolist(),
                            errors_cm=(errors * 100).tolist(),
                        )
                except (
                    FloatingPointError,
                    np.linalg.LinAlgError,
                    OverflowError,
                ) as exc:
                    row = dict(
                        method=name,
                        trajectory=ti,
                        noise_trial=mc,
                        failed=True,
                        reason=str(exc),
                    )
                records.append(row)
    summary = {}
    for name in dict.fromkeys(row["method"] for row in records):
        rows = [r for r in records if r["method"] == name]
        ok = [r for r in rows if not r["failed"]]
        values = {}
        for key in (
            "rmse_cm",
            "peak_cm",
            "milliseconds_per_step",
            "mode_accuracy",
            "switch_delay_s",
            "switch_miss_fraction",
        ):
            nums = [r[key] for r in ok if r.get(key) is not None]
            if nums:
                values[key] = dict(mean=float(np.mean(nums)), std=float(np.std(nums)))
        summary[name] = dict(
            total=len(rows),
            failed=len(rows) - len(ok),
            metrics_on_successful_runs=values,
        )
    return dict(summary=summary, runs=records, example=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent / "data/window_mujoco"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.window, args.trials) < 1:
        parser.error("Positive steps/window/trials required")
    torch.set_num_threads(1)
    splits = {
        name: load_split(args.data_dir / f"planar_{name}.npz")
        for name in ("train", "validation", "test")
    }
    # Guard exact duplicate full trajectories, not random windows.
    signatures = [
        {hashlib.sha256(x.tobytes()).hexdigest() for x, _ in split}
        for split in splits.values()
    ]
    if any(signatures[i] & signatures[j] for i in range(3) for j in range(i)):
        raise ValueError("Overlapping trajectories across splits")
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in args.data_dir.glob("planar_*.npz")
    }
    metadata = dict(
        data_hashes=hashes,
        counts={k: len(v) for k, v in splits.items()},
        initialization="first two noisy positions, zero velocity",
        dt=wi.DT,
        seed=args.seed,
        steps=args.steps,
        window=args.window,
        target_source="analytical IMM teacher; all branches across transitions",
        q_definition="model residual covariance; backward finite-difference truth velocity",
        evaluation="exclude first two shared initialization frames; paired noise",
    )
    names = ["frame1_global", "window_global", "window_local", "window_local_rollout"]
    bundles = {}
    if args.evaluate_only:
        for name in names:
            bundles[name], saved = wi.load_bundle(args.output / f"{name}.pt")
            if saved["data_hashes"] != hashes:
                raise ValueError("Checkpoint dataset mismatch")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2))
        datasets = {}
        for mode in ("global", "local"):
            print("Build teacher records:", mode, flush=True)
            datasets[mode] = (
                wi.build_records(splits["train"], mode, 1000),
                wi.build_records(splits["validation"], mode, 3000),
            )
        for name, length, mode in [
            ("frame1_global", 1, "global"),
            ("window_global", args.window, "global"),
            ("window_local", args.window, "local"),
        ]:
            print("Train", name, flush=True)
            bundles[name], losses = wi.fit_bundle(
                *datasets[mode], length, args.steps, args.seed, args.device
            )
            wi.save_bundle(
                args.output / f"{name}.pt",
                bundles[name],
                {**metadata, "variant": name, "losses": losses, "q_mode": mode},
            )
        print("Build learner-rollout records from training/validation only", flush=True)
        roll_train = wi.build_records(
            splits["train"], "local", 1000, bundles["window_local"]
        )
        roll_val = wi.build_records(
            splits["validation"], "local", 3000, bundles["window_local"]
        )
        # Mix teacher and learner inputs to reduce forgetting; no test feature collection.
        bundles["window_local_rollout"], losses = wi.fit_bundle(
            datasets["local"][0] + roll_train,
            datasets["local"][1] + roll_val,
            args.window,
            args.steps // 2 or 1,
            args.seed,
            args.device,
            initial=bundles["window_local"],
        )
        wi.save_bundle(
            args.output / "window_local_rollout.pt",
            bundles["window_local_rollout"],
            {
                **metadata,
                "variant": "window_local_rollout",
                "losses": losses,
                "q_mode": "local",
            },
        )
    q_nom = wi.spd(
        np.median([wi.q_targets(x, s)[0] for x, s in splits["train"]], axis=0)
    )
    print("Independent test evaluation", flush=True)
    report = evaluate(splits["test"], bundles, q_nom, args.trials)
    (args.output / "evaluation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
