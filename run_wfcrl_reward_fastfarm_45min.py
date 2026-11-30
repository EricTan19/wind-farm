"""Evaluate the frozen WFCRL policies on 45-minute FAST.Farm windows."""

import argparse
import csv
from datetime import datetime, timedelta
import fcntl
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import counterfactual_wake as farm
import run_wfcrl_reward_fastfarm as evaluation
from run_counterfactual_fastfarm_multiseed import copy_frozen
from run_counterfactual_fastfarm_replay import freeze


REFERENCE = evaluation.training.OUTPUT
OUTPUT = REFERENCE.with_name("wfcrl_reward_experiment_45min")
MINUTES = 45
REFERENCE_STEPS = round(MINUTES * farm.INTERVAL / evaluation.native.DT)
RUNNER = Path(__file__).resolve()
ORIGINAL_RUNNER = Path(evaluation.__file__).resolve()


def extend_cases(cases):
    with farm.DATA.open(newline="") as handle:
        measured = {datetime.fromisoformat(row["_id"]): [float(row["ws"]), (float(row["wd"]) + 60) % 360]
                    for row in csv.DictReader(handle)}
    extended = []
    for case in cases:
        start = datetime.fromisoformat(case["start"])
        times = [start + timedelta(minutes=minute) for minute in range(0, MINUTES, 10)]
        samples = [measured[time] for time in times]
        if samples[:len(case["samples"])] != case["samples"]:
            raise ValueError(f"The measured prefix differs from the archived wind: {case['regime']}")
        extended.append({**case, "samples": samples})
    return extended


def prepare(output):
    archived_spec = REFERENCE / "protocol.json"
    archived_native = farm.read_json(REFERENCE / "fastfarm_protocol.json")
    protocol = farm.read_json(archived_spec)
    if (farm.digest(archived_spec) != archived_native["training_protocol_sha256"]
            or farm.digest(ORIGINAL_RUNNER) != archived_native["workflow_sha256"]
            or farm.digest(farm.DATA) != protocol["wind_data_sha256"]):
        raise ValueError("The archived training protocol, runner or wind records have changed")
    if (farm.digest(farm.PREFIX / "bin/FAST.Farm") != archived_native["native_runtime_sha256"]
            or farm.read_json(farm.ROOT / "external/fastfarm-controllers/build.json") != archived_native["controllers"]):
        raise ValueError("The current FAST.Farm runtime does not match the original batch")

    protocol["test"] = extend_cases(protocol["test"])
    protocol["evaluation_45min"] = {
        "archived_training_protocol_sha256": farm.digest(archived_spec),
        "original_evaluation_runner_sha256": farm.digest(ORIGINAL_RUNNER),
        "reference_steps": REFERENCE_STEPS,
        "scored_duration_s": MINUTES * farm.INTERVAL,
        "changing_wind": "Same start dates as the 30-minute tests, continued with the next two measured records.",
    }
    freeze(output / "protocol.json", protocol)
    copy_frozen(REFERENCE / "native_lookup.json", output / "native_lookup.json", archived_native["lookup_sha256"])
    checkpoints = output / "training"
    if not checkpoints.exists():
        checkpoints.symlink_to(REFERENCE / "training", target_is_directory=True)
    if not checkpoints.is_symlink() or checkpoints.resolve() != (REFERENCE / "training").resolve():
        raise ValueError(f"Training directory does not link to the archived checkpoints: {checkpoints}")


def wait_for_previous(pid):
    print(f"Waiting for the 30-minute FAST.Farm coordinator (PID {pid}) to exit.", flush=True)
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(15)


def run_evaluator(output, remaining):
    # Isolate the duration changes in this process. The archived runner still
    # launches its original workers, and this wrapper launches its own workers.
    with patch.object(farm, "MINUTES", MINUTES), patch.object(evaluation, "PAPER_SCORE_STEPS", REFERENCE_STEPS), \
            patch.object(evaluation, "__file__", str(RUNNER)), \
            patch.object(sys, "argv", [str(RUNNER), "--output", str(output), *remaining]):
        evaluation.main()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--after-pid", type=int)
    args, remaining = parser.parse_known_args()
    output = args.output.resolve()
    if "--help" in remaining or "-h" in remaining:
        run_evaluator(output, remaining)
        return
    if output == REFERENCE.resolve() or REFERENCE.resolve() in output.parents:
        parser.error("Choose an output directory separate from the archived experiment")
    if args.after_pid is not None and args.after_pid <= 1:
        parser.error("--after-pid requires a coordinator process ID greater than 1")
    if "--worker" in remaining:
        run_evaluator(output, remaining)
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(output)
        if args.after_pid is not None:
            wait_for_previous(args.after_pid)
        run_evaluator(output, remaining)


if __name__ == "__main__":
    main()
