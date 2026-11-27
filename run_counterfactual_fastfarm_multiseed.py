"""Evaluate saved IPPO seed pairs 1 and 2 on the original FAST.Farm test winds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path

import numpy as np

import counterfactual_wake as farm
import run_counterfactual_fastfarm as evaluation


NEW_SEEDS = (1, 2)
SEEDS = (0, *NEW_SEEDS)
ARMS = farm.ARMS
METRICS = evaluation.METRICS


def copy_frozen(source, destination, sha):
    if farm.digest(source) != sha:
        raise ValueError(f"Original input differs from its saved hash: {source}")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        temporary.write_bytes(source.read_bytes())
        temporary.replace(destination)
    if farm.digest(destination) != sha:
        raise ValueError(f"Staged input differs from the original: {destination}")


def prepare(original, output):
    train_path = original / "protocol.json"
    native_path = original / "native/protocol.json"
    report_path = original / "native/comparison.json"
    train = farm.read_json(train_path)
    native = farm.read_json(native_path)
    report = farm.read_json(report_path)
    train_sha = farm.digest(train_path)
    native_sha = farm.digest(native_path)
    if (native["training_protocol_sha256"] != train_sha or report["status"] != "completed"
            or report["seed"] != 0 or native["seed"] != 0 or train["transfer_seed"] != 0
            or train["native_test"] != native["episodes"] or not set(SEEDS).issubset(train["seeds"])):
        raise ValueError("The original training and FAST.Farm results are incompatible")
    for name, sha in native["source_sha256"].items():
        if farm.digest(farm.ROOT / name) != sha:
            raise ValueError(f"Protocol source or simulator changed: {name}")
    cases = native["episodes"]
    winds = {case["regime"]: train["prepared_sha256"][f"native/{case['regime']}/direction.wnd"]
             for case in cases}
    checkpoints = {}
    for seed in NEW_SEEDS:
        checkpoints[seed] = {}
        for arm in ARMS:
            model = evaluation.training.checkpoint_path(original, arm, seed)
            summary = model.parent / "summary.json"
            saved = farm.read_json(summary)
            if (saved["status"] != "completed" or saved["arm"] != arm or saved["seed"] != seed
                    or saved["protocol_sha256"] != train_sha or farm.digest(model) != saved["checkpoint_sha256"]):
                raise ValueError(f"Invalid trained checkpoint: {model}")
            checkpoints[seed][arm] = {"model_sha256": saved["checkpoint_sha256"],
                                     "summary_sha256": farm.digest(summary)}

    protocol = {
        "seeds": list(NEW_SEEDS), "cases": cases, "training_protocol_sha256": train_sha,
        "original_native_protocol_sha256": native_sha, "original_results_sha256": farm.digest(report_path),
        "original_native_inputs_sha256": {
            regime: farm.read_json(original / "native" / regime /
                                   "greedy_alignment/provenance.json")["inputs_sha256"]
            for regime in winds
        },
        "direction_wnd_sha256": winds, "checkpoints": {str(k): v for k, v in checkpoints.items()},
        "runner_sha256": farm.digest(Path(__file__)),
        "threads_per_worker": native["threads_per_worker"],
        "scored_duration_s": native["scored_duration_s"], "warmup_s": native["warmup_s"],
        "baselines": "Reuse the seed-independent greedy and FLORIS lookup runs from the original batch.",
    }
    path = output / "protocol.json"
    if path.exists() and farm.read_json(path) != protocol:
        raise ValueError("Experiment metadata differs from the prepared extension")
    farm.save_json(path, protocol)

    for seed in NEW_SEEDS:
        stage = output / f"seed_{seed}"
        for arm in ARMS:
            source = evaluation.training.checkpoint_path(original, arm, seed)
            destination = evaluation.training.checkpoint_path(stage, arm, seed)
            hashes = checkpoints[seed][arm]
            copy_frozen(source, destination, hashes["model_sha256"])
            copy_frozen(source.parent / "summary.json", destination.parent / "summary.json",
                        hashes["summary_sha256"])
        for regime, sha in winds.items():
            relative = Path("native") / regime / "direction.wnd"
            copy_frozen(original / relative, stage / relative, sha)
        # Supply only the worker's input fields. The parent manifest keeps the
        # original training protocol and checkpoint identities.
        farm.save_json(stage / "protocol.json", {"transfer_seed": seed, "native_test": cases,
                       "prepared_sha256": {f"native/{r}/direction.wnd": sha for r, sha in winds.items()}})
        farm.save_json(stage / "native/protocol.json", {
            "seed": seed, "checkpoints": checkpoints[seed],
            "extension_protocol_sha256": farm.digest(path),
        })
    return protocol, report


def run_verified(original, output, protocol, seed, case, arm):
    regime = case["regime"]
    stage = output / f"seed_{seed}"
    result = evaluation.run_case(stage, regime, arm, protocol["threads_per_worker"],
                                 farm.digest(stage / "native/protocol.json"))
    folder = stage / "native" / regime / arm
    provenance = farm.read_json(folder / "provenance.json")
    if (result["status"] != "completed" or result["policy"] != arm or result["seed"] != seed
            or result["regime"] != regime or result["duration_s"] != protocol["scored_duration_s"]
            or result["warmup_s"] != protocol["warmup_s"] or result["command_envelope_violations"] != 0
            or provenance["inputs_sha256"] != protocol["original_native_inputs_sha256"][regime]
            or provenance["native_wind_sha256"] != protocol["direction_wnd_sha256"][regime]):
        raise ValueError(f"Audit failed for saved run: {folder}")
    reference = original / "native" / regime / "greedy_alignment"
    frames = round(protocol["warmup_s"] / evaluation.native.DT)
    power = [f"turbine_{i}_power_mw" for i in range(1, 4)]
    warmups = [[[r[k] for k in power] for r in evaluation.load_trace(p, "trajectory.csv")[:frames]]
               for p in (folder, reference)]
    np.testing.assert_allclose(*warmups, rtol=0, atol=1e-6)
    decisions = evaluation.load_trace(folder, "decisions.csv")[::10]
    np.testing.assert_array_equal([r["minute"] for r in decisions], [0, 10, 20])
    np.testing.assert_allclose([[r["observed_speed_m_s"], r["observed_direction_deg"]] for r in decisions],
                               case["samples"], rtol=0, atol=0.025)
    return result


def means(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def contrast(pairs):
    """Treat each (seed, wind) as matched, with one observation per policy."""
    pair_differences = [
        {"seed": learned["seed"], "regime": learned["regime"],
         **{metric: learned[metric] - ref[metric] for metric in METRICS}}
        for learned, ref in pairs
    ]
    energy_change = sum(p["energy_kwh"] for p in pair_differences)
    return {"pairs": pair_differences, "mean_change": means(pair_differences),
            "energy_change_percent": 100 * energy_change / sum(ref["energy_kwh"] for _, ref in pairs),
            "energy_wins": sum(p["energy_kwh"] > 0 for p in pair_differences),
            "less_yaw_wins": sum(p["measured_yaw_deg"] < 0 for p in pair_differences),
            "joint_wins": sum(p["energy_kwh"] > 0 and p["measured_yaw_deg"] < 0 for p in pair_differences)}


def summarize(output, protocol, original_report, added):
    originals = {(r["seed"], r["regime"], r["policy"]): r for r in original_report["runs"]}
    results = {**originals, **added}
    winds = [case["regime"] for case in protocol["cases"]]
    pairs = [(results[s, r, ARMS[1]], results[s, r, ARMS[0]]) for s in SEEDS for r in winds]
    comparisons = {
        f"{arm}_vs_{baseline}": contrast([(results[s, r, arm], results[None, r, baseline])
                                          for s in SEEDS for r in winds])
        for arm in ARMS for baseline in farm.BASELINES
    }
    averages = {arm: means([r for r in results.values() if r["policy"] == arm])
                for arm in evaluation.POLICIES}
    report = {"status": "completed", "ppo_training_seeds": list(SEEDS), "distinct_winds": len(winds),
              "new_rollouts": len(added), "total_rollouts": len(results),
              "per_episode_means": averages, "counterfactual_vs_shared": contrast(pairs),
              "by_seed": {str(s): contrast([p for p in pairs if p[0]["seed"] == s]) for s in SEEDS},
              "by_wind": {r: contrast([p for p in pairs if p[0]["regime"] == r]) for r in winds},
              "conventional_baseline_comparisons": comparisons,
              "runs": list(results.values())}
    farm.save_json(output / "comparison.json", report)
    outcome = report["counterfactual_vs_shared"]
    print(f"Counterfactual vs shared: {outcome['energy_change_percent']:+.2f}% energy, "
          f"{outcome['mean_change']['measured_yaw_deg']:+.1f}° measured yaw per episode.", flush=True)


def batch(original, output, protocol, report):
    tasks = [(seed, case, arm) for seed in NEW_SEEDS for case in protocol["cases"] for arm in ARMS]
    total = len(tasks)
    complete = {}
    progress = output / "progress.json"
    active = []

    def update(status, **details):
        farm.save_json(progress, {"status": status, "pid": os.getpid(), "total": total,
                                  "completed_count": len(complete), "completed": list(complete),
                                  "active": active, **details})

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for seed in NEW_SEEDS:
                for case in protocol["cases"]:
                    regime = case["regime"]
                    active = [(seed, regime, arm) for arm in ARMS]
                    update("running")
                    futures = {pool.submit(run_verified, original, output, protocol, seed, case, arm):
                               (seed, regime, arm) for arm in ARMS}
                    for future in as_completed(futures):
                        key = futures[future]
                        complete[key] = future.result()
                        active.remove(key)
                        update("running")
                        print(f"Completed {len(complete)}/{total}: seed {seed}, {regime}, {key[2]}", flush=True)
        summarize(output, protocol, report, complete)
        update("completed")
    except Exception as error:
        update("failed", error=str(error))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path, default=farm.OUT,
                        help="Experiment directory used for the initial FAST.Farm comparison.")
    args = parser.parse_args()
    original = args.output.resolve()
    output = original / "native_multiseed"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, report = prepare(original, output)
        if not args.prepare:
            batch(original, output, protocol, report)


if __name__ == "__main__":
    main()
