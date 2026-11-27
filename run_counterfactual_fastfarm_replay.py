"""Compare an original yaw command with a one-turbine hold in FAST.Farm."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import counterfactual_wake as farm
import run_counterfactual_fastfarm as evaluation
from run_counterfactual_fastfarm_multiseed import copy_frozen


BASE = farm.OUT
OUT = BASE / "crossing_yaw_replay"
REGIME = "crosses_270"
ARM = "difference_reward"
SEED = 0
TURBINE = 1
HORIZONS = (60, 300)
BRANCHES = ("actual", "hold")
TARGETS = [f"turbine_{n}_target_compass_offset_deg" for n in range(1, 4)]
ORIGINAL = BASE / "native" / REGIME / ARM


def freeze(path, value):
    if path.exists() and farm.read_json(path) != value:
        raise ValueError(f"Frozen replay inputs differ: {path}")
    farm.save_json(path, value)


def prepare():
    native_file = BASE / "native/protocol.json"
    native = farm.read_json(native_file)
    training = farm.read_json(BASE / "protocol.json")
    for path, sha in native["source_sha256"].items():
        if farm.digest(farm.ROOT / path) != sha:
            raise ValueError(f"Original source or runtime has changed: {path}")
    if (native["training_protocol_sha256"] != farm.digest(BASE / "protocol.json")
            or native["seed"] != SEED):
        raise ValueError("Original training and FAST.Farm protocols do not match")
    reference = farm.read_json(ORIGINAL / "summary.json")
    native_sha = farm.digest(native_file)
    if reference["status"] != "completed" or reference["native_protocol_sha256"] != native_sha:
        raise ValueError("A completed original crossing run is required")
    history = evaluation.load_trace(ORIGINAL, "decisions.csv")
    after_crossing = next(i for i, row in enumerate(history[1:], 1)
                          if history[i - 1]["observed_direction_deg"] >= farm.CENTER
                          and row["observed_direction_deg"] < farm.CENTER)
    minute = int(history[after_crossing]["minute"])
    start = native["warmup_s"] + minute * farm.INTERVAL
    if start + max(HORIZONS) > native["warmup_s"] + native["scored_duration_s"]:
        raise ValueError("Selected decision has insufficient follow-up time")
    previous, original = [history[i][TARGETS[TURBINE - 1]] for i in (after_crossing - 1, after_crossing)]
    if abs(previous - original) < 1e-6:
        raise ValueError("The preselected turbine is already holding")

    path = Path("native") / REGIME / "direction.wnd"
    checkpoint = evaluation.training.checkpoint_path(BASE, ARM, SEED)
    checkpoint_sha = native["checkpoint_sha256"][ARM]
    checkpoint_summary = checkpoint.parent / "summary.json"
    if farm.read_json(checkpoint_summary)["protocol_sha256"] != native["training_protocol_sha256"]:
        raise ValueError("Saved policy does not belong to the original training protocol")
    protocol = {
        "selection": "First seed-0 counterfactual IPPO decision after observed wind crosses below "
                     "270 degrees. Preselect the most upstream turbine.",
        "seed": SEED, "turbine": TURBINE, "minute": minute, "native_start_s": start,
        "observed_bearing_deg": history[after_crossing]["observed_direction_deg"],
        "original_increment_deg": original - previous, "previous_compass_offset_deg": previous,
        "original_target_compass_offset_deg": original, "horizons_s": list(HORIZONS),
        "continuation": "Identical frozen deterministic policies in both branches. Replace only the "
                        "selected turbine's action at the selected minute with zero increment.",
        "threads_per_worker": native["threads_per_worker"],
        "reference_protocol_sha256": native_sha, "checkpoint_sha256": checkpoint_sha,
        "reference_decisions_sha256": farm.digest(ORIGINAL / "decisions.csv"),
        "reference_inputs_sha256": farm.read_json(ORIGINAL / "provenance.json")["inputs_sha256"],
        "inflow_sha256": training["prepared_sha256"][str(path)],
        "runner_sha256": farm.digest(Path(__file__)),
    }
    freeze(OUT / "protocol.json", protocol)
    for branch in BRANCHES:
        stage = OUT / branch
        copy_frozen(BASE / path, stage / path, protocol["inflow_sha256"])
        dest = evaluation.training.checkpoint_path(stage, ARM, SEED)
        copy_frozen(checkpoint, dest, checkpoint_sha)
        copy_frozen(checkpoint_summary, dest.parent / "summary.json", farm.digest(checkpoint_summary))
        freeze(stage / "protocol.json", {"transfer_seed": SEED, "native_test": native["episodes"],
                                        "prepared_sha256": {str(path): protocol["inflow_sha256"]}})
        freeze(stage / "native/protocol.json",
               {"replay_protocol_sha256": farm.digest(OUT / "protocol.json"), "branch": branch})
    return protocol


def worker(branch, protocol):
    frozen_controller = evaluation.controller

    def factory(output, arm, seed):
        act = frozen_controller(output, arm, seed)

        def at_decision(heading, travel, speed, direction, minute):
            actions = act(heading, travel, speed, direction, minute)
            if branch == "hold" and minute == protocol["minute"]:
                actions[protocol["turbine"] - 1] = 0.0
            return actions

        return at_decision

    with patch.object(evaluation, "controller", factory):
        evaluation.worker(OUT / branch, REGIME, ARM, protocol["threads_per_worker"])


def folder_for(branch):
    return OUT / branch / "native" / REGIME / ARM


def run_branch(branch, protocol):
    folder = folder_for(branch)
    expected = farm.digest(OUT / branch / "native/protocol.json")
    summary = folder / "summary.json"
    if not summary.exists():
        if folder.exists():
            folder.rename(folder.with_name(f"{ARM}_partial_{time.time_ns()}"))
        folder.mkdir(parents=True)
        with (folder / "console.log").open("w") as log:
            subprocess.run([sys.executable, __file__, "--worker", branch],
                           env=evaluation.native.native_environment(farm.PREFIX, protocol["threads_per_worker"]),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    result = farm.read_json(summary)
    if result["status"] != "completed" or result["native_protocol_sha256"] != expected:
        raise ValueError(f"Replay summary did not match its frozen protocol: {summary}")
    actual_inputs = farm.read_json(folder / "provenance.json")["inputs_sha256"]
    if actual_inputs != protocol["reference_inputs_sha256"]:
        raise ValueError(f"Replay uses different simulator inputs: {folder}")
    return result


def native_trace(folder):
    t, power, yaw = None, [], []
    for n in range(1, 4):
        out = folder / "simulator/FarmInputs" / f"Case.T{n}.out"
        frame, units = evaluation.native.read_native_output(out)
        if t is None:
            t = frame["Time"]
        np.testing.assert_array_equal(frame["Time"], t)
        if units["GenPwr"] != "(kW)" or units["YawPzn"] != "(deg)":
            raise ValueError(f"Unexpected native output units: {out}")
        power.append(frame["GenPwr"])
        yaw.append(frame["YawPzn"])
    return t, np.column_stack(power), np.column_stack(yaw)


def analyze(protocol):
    minute = protocol["minute"]
    turbine = protocol["turbine"] - 1
    native_start = protocol["native_start_s"]
    if farm.digest(ORIGINAL / "decisions.csv") != protocol["reference_decisions_sha256"]:
        raise ValueError("The reference trajectory changed during the replay")
    paths = [ORIGINAL, *(folder_for(branch) for branch in BRANCHES)]
    decisions = [np.array([[r[k] for k in TARGETS] for r in evaluation.load_trace(folder, "decisions.csv")])
                 for folder in paths]
    recorded, actual, hold = decisions
    np.testing.assert_allclose(actual, recorded, atol=1e-6, rtol=0)
    np.testing.assert_allclose(hold[:minute], actual[:minute], atol=1e-6, rtol=0)
    target = actual[minute].copy()
    target[turbine] = actual[minute - 1, turbine]
    np.testing.assert_allclose(hold[minute], target, atol=1e-6, rtol=0)
    reference, moved, held = (native_trace(folder) for folder in paths)
    t, move_kw, move_yaw = moved
    np.testing.assert_array_equal(reference[0], t)
    np.testing.assert_array_equal(held[0], t)
    np.testing.assert_allclose(move_kw, reference[1], rtol=0, atol=0.01)
    prefix = t <= native_start
    np.testing.assert_allclose(move_kw[prefix], held[1][prefix], rtol=0, atol=0.01)
    np.testing.assert_allclose(move_yaw[prefix], held[2][prefix], rtol=0, atol=1e-5)

    horizons = {}
    for duration in protocol["horizons_s"]:
        mask = (t >= native_start) & (t <= native_start + duration)
        np.testing.assert_array_equal(t[mask][[0, -1]], [native_start, native_start + duration])
        move_energy = np.trapz(move_kw[mask], t[mask], axis=0) / 3600
        hold_energy = np.trapz(held[1][mask], t[mask], axis=0) / 3600
        delta = move_energy - hold_energy
        net = float(delta.sum())
        horizons[str(duration)] = {
            "move_kwh": float(move_energy.sum()), "hold_kwh": float(hold_energy.sum()),
            "move_minus_hold_kwh": net, "per_turbine_move_minus_hold_kwh": delta.tolist(),
            "higher_gross_energy": "move" if net > 0 else "hold" if net < 0 else "tie",
        }
    values = list(horizons.values())
    native_report = {
        "status": "completed", "protocol": protocol, "horizons": horizons,
        "ranking_reversed": values[0]["move_minus_hold_kwh"] * values[-1]["move_minus_hold_kwh"] < 0,
        "maximum_pre_branch_power_difference_kw": float(np.abs(move_kw[prefix] - held[1][prefix]).max()),
        "maximum_actual_replay_vs_original_power_difference_kw": float(np.abs(move_kw - reference[1]).max()),
    }
    farm.save_json(OUT / "comparison.json", native_report)
    for duration, row in horizons.items():
        print(f"{duration}s: move minus hold = {row['move_minus_hold_kwh']:+.5f} kWh "
              f"({row['higher_gross_energy']} higher)", flush=True)


def batch(protocol):
    progress = OUT / "progress.json"
    completed = []
    try:
        farm.save_json(progress, {"status": "running", "pid": os.getpid(), "completed": completed, "total": 2})
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {executor.submit(run_branch, branch, protocol): branch for branch in BRANCHES}
            for future in as_completed(futures):
                future.result()
                completed.append(futures[future])
                farm.save_json(progress, {"status": "running", "pid": os.getpid(),
                                          "completed": completed, "total": 2})
        analyze(protocol)
        farm.save_json(progress, {"status": "completed", "completed": completed, "total": 2})
    except Exception as error:
        farm.save_json(progress, {"status": "failed", "completed": completed, "total": 2, "error": str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--worker", choices=BRANCHES)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, farm.read_json(OUT / "protocol.json"))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare()
        if not args.prepare:
            batch(protocol)


if __name__ == "__main__":
    main()
