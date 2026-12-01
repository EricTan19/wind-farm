"""Evaluate the frozen WFCRL policies on 45-minute FAST.Farm windows."""

import argparse
import csv
from datetime import datetime, timedelta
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


def prepare(output, source, exact_archive):
    training_spec = source / "protocol.json"
    protocol = farm.read_json(training_spec)
    if farm.digest(farm.DATA) != protocol["wind_data_sha256"]:
        raise ValueError("The training wind data has changed")
    if exact_archive:
        archived_native = farm.read_json(source / "fastfarm_protocol.json")
        if farm.digest(training_spec) != archived_native["training_protocol_sha256"]:
            raise ValueError("The archived training protocol has changed")
        if (farm.digest(evaluation.native.executable(farm.PREFIX)) != archived_native["native_runtime_sha256"]
                or farm.read_json(farm.ROOT / "external/fastfarm-controllers/build.json") != archived_native["controllers"]):
            raise ValueError("The current FAST.Farm runtime does not match the original batch")
        copy_frozen(source / "native_lookup.json", output / "native_lookup.json", archived_native["lookup_sha256"])

    protocol["test"] = extend_cases(protocol["test"])
    protocol["training_directory"] = str(source)
    protocol["evaluation_45min"] = {
        "source_training_protocol_sha256": farm.digest(training_spec),
        "reference_steps": REFERENCE_STEPS,
        "scored_duration_s": MINUTES * farm.INTERVAL,
        "changing_wind": "Same start dates as the 30-minute tests, continued with the next two measured records.",
    }
    freeze(output / "protocol.json", protocol)


def wait_for_previous(pid):
    print(f"Waiting for the 30-minute FAST.Farm coordinator (PID {pid}) to exit.", flush=True)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER (process already exited)
                return
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) != 0:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)
        return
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
    parser.add_argument("--training-output", type=Path)
    parser.add_argument("--after-pid", type=int)
    args, remaining = parser.parse_known_args()
    output = args.output.resolve()
    source = (args.training_output or REFERENCE).resolve()
    if "--help" in remaining or "-h" in remaining:
        run_evaluator(output, remaining)
        return
    if output == source or source in output.parents:
        parser.error("Choose an output directory separate from the training experiment")
    if args.after_pid is not None and args.after_pid <= 1:
        parser.error("--after-pid requires a coordinator process ID greater than 1")
    if "--worker" in remaining:
        run_evaluator(output, remaining)
        return

    output.mkdir(parents=True, exist_ok=True)
    with evaluation.native.exclusive_lock(output / ".coordinator.lock"):
        prepare(output, source, exact_archive=args.training_output is None)
        if args.after_pid is not None:
            wait_for_previous(args.after_pid)
        run_evaluator(output, remaining)


if __name__ == "__main__":
    main()
