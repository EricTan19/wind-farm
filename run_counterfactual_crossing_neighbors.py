"""Test additional initial yaw decisions around the saved FAST.Farm wind crossing."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import run_counterfactual_fastfarm_replay as replay


farm = replay.farm
OUT = replay.BASE / "crossing_yaw_neighbors"
ACTUAL = replay.folder_for("actual")
NEIGHBORS = ((-1, 1), (0, 2), (1, 1))


def prepare():
    prior_path = replay.OUT / "comparison.json"
    prior = farm.read_json(prior_path)
    common = prior["protocol"]
    if (prior["status"] != "completed" or prior["maximum_actual_replay_vs_original_power_difference_kw"] > 0.01
            or common["runner_sha256"] != farm.digest(Path(replay.__file__))):
        raise ValueError("The original-action branch must be verified and reusable")
    reference = farm.read_json(replay.BASE / "native/protocol.json")
    if farm.digest(replay.BASE / "native/protocol.json") != common["reference_protocol_sha256"]:
        raise ValueError("The original native protocol has changed")
    for name, sha in reference["source_sha256"].items():
        if farm.digest(farm.ROOT / name) != sha:
            raise ValueError(f"Original native source or runtime has changed: {name}")
    if farm.read_json(ACTUAL / "provenance.json")["inputs_sha256"] != common["reference_inputs_sha256"]:
        raise ValueError("The verified original-action branch has mismatched native inputs")

    history = replay.evaluation.load_trace(ACTUAL, "decisions.csv")
    cases = {}
    for offset, turbine in NEIGHBORS:
        minute = common["minute"] + offset
        name = f"minute_{minute:02d}_turbine_{turbine}"
        k = replay.TARGETS[turbine - 1]
        previous, target = history[minute - 1][k], history[minute][k]
        if abs(target - previous) < 1e-6:
            raise ValueError(f"Selected decision already holds: {name}")
        cases[name] = {
            **common, "selection": "Preselect turbine 1 one minute before and one minute after the "
                                   "original crossing decision, and turbine 2 at that decision.",
            "minute": minute, "turbine": turbine,
            "native_start_s": reference["warmup_s"] + minute * farm.INTERVAL,
            "observed_bearing_deg": history[minute]["observed_direction_deg"],
            "previous_compass_offset_deg": previous, "original_target_compass_offset_deg": target,
            "original_increment_deg": target - previous, "runner_sha256": farm.digest(Path(__file__)),
            "verified_reference_report_sha256": farm.digest(prior_path),
        }
    replay.freeze(OUT / "protocol.json", {
        "cases": cases, "reference_report_sha256": farm.digest(prior_path),
        "shared_reference": "The original-action replay previously matched the archived trajectory exactly.",
    })

    rel = Path("native") / replay.REGIME / "direction.wnd"
    staged_reference = replay.OUT / "actual"
    model = replay.evaluation.training.checkpoint_path(staged_reference, replay.ARM, replay.SEED)
    for key, case in cases.items():
        case_root = OUT / key
        stage = case_root / "hold"
        replay.copy_frozen(staged_reference / rel, stage / rel, common["inflow_sha256"])
        model_destination = replay.evaluation.training.checkpoint_path(stage, replay.ARM, replay.SEED)
        replay.copy_frozen(model, model_destination, common["checkpoint_sha256"])
        model_summary = model.parent / "summary.json"
        replay.copy_frozen(model_summary, model_destination.parent / "summary.json", farm.digest(model_summary))
        replay.freeze(case_root / "protocol.json", case)
        replay.freeze(stage / "protocol.json", {
            "transfer_seed": replay.SEED, "native_test": reference["episodes"],
            "prepared_sha256": {str(rel): common["inflow_sha256"]},
        })
        replay.freeze(stage / "native/protocol.json", {
            "branch": "hold", "case_protocol_sha256": farm.digest(case_root / "protocol.json"),
        })
    return cases, prior


def hold_folder(key):
    return OUT / key / "hold" / "native" / replay.REGIME / replay.ARM


def worker(key):
    case_root = OUT / key
    case = farm.read_json(case_root / "protocol.json")
    with patch.object(replay, "OUT", case_root):
        replay.worker("hold", case)


def run_hold(key, case):
    root = OUT / key
    hold = hold_folder(key)
    summary_file = hold / "summary.json"
    if not summary_file.exists():
        if hold.exists():
            hold.rename(hold.with_name(f"{hold.name}_partial_{time.time_ns()}"))
        hold.mkdir(parents=True)
        env = replay.evaluation.native.native_environment(farm.PREFIX, case["threads_per_worker"])
        with (hold / "console.log").open("w") as log:
            subprocess.run([sys.executable, __file__, "--worker", key], env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = farm.read_json(summary_file)
    if (summary["status"] != "completed"
            or summary["native_protocol_sha256"] != farm.digest(root / "hold/native/protocol.json")
            or farm.read_json(hold / "provenance.json")["inputs_sha256"] != case["reference_inputs_sha256"]):
        raise ValueError(f"Saved hold branch does not match its paired reference: {hold}")


def score(key, case):
    root = OUT / key
    hold = hold_folder(key)
    print(f"{key} audited:", flush=True)
    with patch.object(replay, "OUT", root), patch.object(
            replay, "folder_for", lambda branch: ACTUAL if branch == "actual" else hold):
        replay.analyze(case)
    return farm.read_json(root / "comparison.json")


def report(results, prior):
    def row(result):
        p = result["protocol"]
        return {"minute": p["minute"], "turbine": p["turbine"], "yaw_increment_deg": p["original_increment_deg"],
                "horizons": result["horizons"], "ranking_reversed": result["ranking_reversed"],
                "maximum_pre_branch_power_difference_kw": result["maximum_pre_branch_power_difference_kw"]}

    windows = sorted([row(prior), *(row(result) for result in results.values())],
                     key=lambda r: (r["minute"], r["turbine"]))
    farm.save_json(OUT / "comparison.json", {
        "status": "completed", "new_hold_replays": len(results), "evaluated_decisions": windows,
        "ranking_reversals": sum(window["ranking_reversed"] for window in windows),
        "scope": "Descriptive results for nearby decisions from one frozen policy seed and one wind sequence.",
    })


def batch(cases, prior, jobs):
    progress = OUT / "progress.json"
    results, errors = {}, {}

    def update(status):
        farm.save_json(progress, {"status": status, "pid": os.getpid(), "total": len(cases),
                                  "completed": list(results), "errors": errors})

    update("running")
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = {executor.submit(run_hold, key, case): key for key, case in cases.items()}
        for future in as_completed(futures):
            key = futures[future]
            try:
                future.result()
                results[key] = score(key, cases[key])
            except Exception as error:
                errors[key] = str(error)
            update("running")
    if errors:
        update("failed")
        raise RuntimeError(f"Unresolved FAST.Farm replays: {errors}")
    report(results, prior)
    update("completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--worker")
    parser.add_argument("--jobs", default=3, type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases, prior = prepare()
        if not args.prepare:
            batch(cases, prior, args.jobs)


if __name__ == "__main__":
    main()
