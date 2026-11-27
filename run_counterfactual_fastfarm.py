"""Compare frozen counterfactual and shared IPPO with conventional FAST.Farm baselines."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import counterfactual_wake as farm
import fastfarm_backend as native
import train_counterfactual_ippo as training

DURATION = farm.INTERVAL * farm.MINUTES
POLICIES = (*farm.BASELINES, *farm.ARMS)
METRICS = ("energy_kwh", "measured_yaw_deg", "commanded_yaw_deg", "mean_blade_root_load_indicator")
LABELS = ("Greedy alignment", "Static FLORIS lookup", "Shared-reward IPPO", "Counterfactual IPPO")


def frozen_native_protocol(output, spec, threads):
    training_protocol = output / "protocol.json"
    for name, sha in spec["prepared_sha256"].items():
        if farm.digest(output / name) != sha:
            raise ValueError(f"Prepared input changed: {name}")
    checkpoints = {}
    for arm in farm.ARMS:
        path = training.checkpoint_path(output, arm, spec["transfer_seed"])
        summary = farm.read_json(path.parent / "summary.json")
        if (farm.digest(path) != summary["checkpoint_sha256"]
                or farm.digest(training_protocol) != summary["protocol_sha256"]):
            raise ValueError(f"Checkpoint differs from the matched training protocol: {path}")
        checkpoints[arm] = farm.digest(path)
    protocol = {"training_protocol_sha256": farm.digest(training_protocol), "episodes": spec["native_test"],
                "seed": spec["transfer_seed"], "checkpoint_sha256": checkpoints,
                "scored_duration_s": DURATION, "warmup_s": farm.WARMUP, "threads_per_worker": threads,
                "floris_lookup": "Direct steady-state FLORIS optimum over upstream heading pairs at the "
                                 "nearest speed/direction knot. Downstream turbine faces observed wind.",
                "greedy_alignment": "Set all three heading goals to the observed upstream wind direction.",
                "native_observations": "Causal turbine-1 hub speed and direction at the decision boundary. "
                                       "Every controller uses the same observation and target constraints.",
                "load_indicator": "Mean absolute six native blade-root moments, scaled by 1e7.",
                "source_sha256": {str(path.relative_to(farm.ROOT)): farm.digest(path) for path in
                                  (Path(__file__), Path(native.__file__), Path(training.__file__),
                                   Path(farm.__file__), farm.PREFIX / "bin/FAST.Farm",
                                   farm.ROOT / "external/fastfarm-controllers/build.json")}}
    path = output / "native" / "protocol.json"
    if path.exists() and farm.read_json(path) != protocol:
        raise ValueError("The native evaluation differs from its frozen protocol.")
    farm.save_json(path, protocol)
    return farm.digest(path)


def controller(output, arm, seed):
    if arm in farm.ARMS:
        agents = training.trained_agents(output, arm, seed)

        def learned(heading, travel, speed, direction, minute):
            obs = farm.observations(heading, travel, speed, direction, minute)[None]
            return training.decision(agents, obs, deterministic=True)[0]

        return learned
    if arm == "greedy_alignment":
        return lambda heading, travel, speed, direction, minute: farm.wrap(direction - farm.CENTER) - heading
    table = farm.read_json(output / "lookup.json")
    speeds = np.asarray(table["speeds"])
    directions = np.asarray(table["directions"])
    offsets = np.asarray(table["yaw_offsets"])

    def lookup(heading, travel, speed, direction, minute):
        i = np.abs(speeds - speed).argmin()
        j = np.abs(directions - direction).argmin()
        return farm.wrap(direction - farm.CENTER - offsets[i, j]) - heading

    return lookup


def load_trace(folder, name):
    with (folder / name).open() as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def verify_commands(records, decisions, target_travel, warmup, duration):
    np.testing.assert_allclose([r["native_time_s"] for r in records],
                              np.arange(native.DT, warmup + duration + native.DT, native.DT),
                              rtol=0, atol=1e-9)
    targets = np.asarray([[r[f"turbine_{i+1}_target_compass_offset_deg"] for i in range(3)] for r in decisions])
    np.testing.assert_equal(len(targets), duration // farm.INTERVAL)
    applied = np.asarray([[r[f"turbine_{i+1}_target_compass_offset_deg"] for i in range(3)] for r in records])
    prefix = round(warmup / native.DT)
    np.testing.assert_array_equal(applied[:prefix], np.zeros((prefix, 3)))
    np.testing.assert_allclose(applied[prefix:], np.repeat(targets, round(farm.INTERVAL / native.DT), axis=0),
                              rtol=0, atol=1e-9)
    moves = np.abs(np.diff(targets, axis=0, prepend=np.zeros((1, 3))))
    np.testing.assert_allclose(moves.sum(axis=0), target_travel, rtol=0, atol=1e-8)
    allowance = (np.arange(len(targets)) + 1)[:, None] * farm.INTERVAL * farm.TRAVEL_PER_SECOND
    if (abs(targets).max() > farm.HEADING_LIMIT + 1e-8 or moves.max() > farm.INCREMENT_LIMIT + 1e-8
            or np.any(moves.cumsum(axis=0) > allowance + 1e-8)):
        raise ValueError("Native commands exceeded the matched actuator envelope")


def worker(output, regime, arm, threads, smoke=False):
    os.environ.update(native.native_environment(farm.PREFIX, threads))
    torch.set_num_threads(1)
    from wfcrl import environments  # Upstream package initialization before its interface import.
    from wfcrl.interface import FastFarmInterface
    from mpi4py import MPI

    class PatientFastFarmInterface(FastFarmInterface):
        def _wait_for_sim_output(self):
            while not self._comm.Iprobe(source=self._target_process_rank, tag=self.MEASURES_TAG):
                time.sleep(0.01)
            return super()._wait_for_sim_output()

    spec = farm.read_json(output / "protocol.json")
    seed = spec["transfer_seed"]
    case = output / "native" / regime
    folder = case / arm if not smoke else case / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    act = controller(output, arm, seed)
    warmup, duration = (30, farm.INTERVAL) if smoke else (farm.WARMUP, DURATION)
    total = round((warmup + duration) / native.DT)
    warm_frames = round(warmup / native.DT)
    frames_per_decision = round(farm.INTERVAL / native.DT)
    wind_file = case / "direction.wnd"
    if farm.digest(wind_file) != spec["prepared_sha256"][str(wind_file.relative_to(output))]:
        raise ValueError(f"Native wind file changed: {wind_file}")
    filename, simulator = native.prepare_case(folder, total, wind_file)
    config_hashes = {str(p.relative_to(simulator)): farm.digest(p) for p in simulator.rglob("*") if p.is_file()}
    interface = PatientFastFarmInterface(num_turbines=3, fstf_file=str(filename), max_iter=total,
                                        fast_farm_executable=str(farm.PREFIX / "bin/FAST.Farm"),
                                        default_avg_window=1)
    farm.save_json(folder / "provenance.json", {"inputs_sha256": config_hashes, "regime": regime, "arm": arm,
                                              "native_wind_sha256": farm.digest(wind_file), "seed": seed})
    start = time.monotonic()
    interface.init()
    heading, travel = np.zeros((2, 3))
    records, decisions = [], []
    heading_columns = [f"turbine_{i+1}_target_compass_offset_deg" for i in range(3)]
    try:
        with (folder / "trajectory.csv").open("w", newline="", buffering=1) as trace, (
                folder / "decisions.csv").open("w", newline="", buffering=1) as logged_decisions:
            writer, decision_writer = None, None
            for index in range(total):
                scored = index - warm_frames
                if scored >= 0 and scored % frames_per_decision == 0:
                    minute = scored // frames_per_decision
                    speed = float(interface.get_measure("wind_speed")[0])
                    direction = (2 * farm.CENTER - float(interface.get_measure("wind_direction")[0])) % 360.0
                    action = act(heading, travel, speed, direction, minute)
                    if not np.isfinite(action).all():
                        raise ValueError("Nonfinite yaw command")
                    target = farm.project(heading, travel, action, minute)
                    travel += np.abs(target - heading)
                    heading = target
                    decision = {"minute": minute, "observed_speed_m_s": speed, "observed_direction_deg": direction,
                                **dict(zip(heading_columns, heading))}
                    if decision_writer is None:
                        decision_writer = csv.DictWriter(logged_decisions, fieldnames=list(decision))
                        decision_writer.writeheader()
                    decision_writer.writerow(decision)
                    decisions.append(decision)
                # FAST.Farm yaw is counterclockwise. A positive compass offset has negative native yaw.
                done = interface.update_command(yaw=-heading)
                time_s = (index + 1) * native.DT
                measures = interface.get_all_measures()
                row = {"native_time_s": time_s, "load_indicator": float(np.abs(interface.get_measure("load")).mean() / 1e7),
                       **dict(zip(heading_columns, heading))}
                for i in range(3):
                    row[f"turbine_{i+1}_power_mw"] = float(measures["power"].iloc[i] / 1e6)
                    row[f"turbine_{i+1}_measured_native_yaw_deg"] = float(measures["yaw"].iloc[i])
                records.append(row)
                if writer is None:
                    writer = csv.DictWriter(trace, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                if index % frames_per_decision == 0:
                    farm.save_json(folder / "progress.json", {"native_time_s": time_s, "total_time_s": warmup + duration,
                                                             "wall_seconds": time.monotonic() - start})
                if done != (index == total - 1):
                    raise RuntimeError("FAST.Farm ended at an unexpected exchange")
    except Exception:
        import traceback
        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
        raise
    else:
        if not MPI.Is_finalized():
            MPI.Finalize()
    verify_commands(records, decisions, travel, warmup, duration)
    cutoff = round(warmup / native.DT)
    metrics = native.physical_metrics(simulator, warmup, duration, records)
    farm.save_json(folder / "summary.json", {
        "status": "completed", "regime": regime, "policy": arm, "seed": seed if arm in farm.ARMS else None,
        "native_protocol_sha256": None if smoke else farm.digest(output / "native" / "protocol.json"),
        "warmup_s": warmup, "duration_s": duration,
        "energy_kwh": metrics["energy_mwh"] * 1000.0,
        "commanded_yaw_deg": float(travel.sum()), "measured_yaw_deg": sum(metrics["actual_yaw_travel_deg"]),
        "mean_blade_root_load_indicator": float(np.mean([r["load_indicator"] for r in records[cutoff:]])),
        "command_envelope_violations": 0, "wall_seconds": time.monotonic() - start, **metrics})
    farm.save_json(folder / "progress.json", {"status": "completed"})


def run_case(output, regime, arm, threads, protocol_hash):
    folder = output / "native" / regime / arm
    summary = folder / "summary.json"
    if summary.exists():
        result = farm.read_json(summary)
        if result["native_protocol_sha256"] != protocol_hash:
            raise ValueError(f"The cached run uses different inputs: {folder}")
        return result
    if folder.exists():
        folder.rename(folder.with_name(f"{arm}_partial_{time.time_ns()}"))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "console.log").open("w") as log:
        subprocess.run([sys.executable, __file__, "--output", str(output), "--threads", str(threads),
                        "--worker", regime, arm], stdout=log, stderr=subprocess.STDOUT,
                       env=native.native_environment(farm.PREFIX, threads), check=True)
    return farm.read_json(summary)


def audit_match(output, regime):
    base = output / "native" / regime
    ref = base / farm.BASELINES[0]
    expected = farm.read_json(ref / "provenance.json")["inputs_sha256"]
    reference = load_trace(ref, "trajectory.csv")
    frames = round(farm.WARMUP / native.DT)
    columns = [f"turbine_{i+1}_power_mw" for i in range(3)]
    warmup = np.array([[row[key] for key in columns] for row in reference[:frames]])
    for arm in POLICIES[1:]:
        folder = base / arm
        if farm.read_json(folder / "provenance.json")["inputs_sha256"] != expected:
            raise ValueError(f"Native plant inputs differ for {regime}/{arm}")
        current = load_trace(folder, "trajectory.csv")
        np.testing.assert_allclose([[row[key] for key in columns] for row in current[:frames]],
                                   warmup, rtol=0, atol=1e-6)
    cases = farm.read_json(output / "protocol.json")["native_test"]
    samples = next(row["samples"] for row in cases if row["regime"] == regime)
    for arm in POLICIES:
        sampled = load_trace(base / arm, "decisions.csv")[::10]
        np.testing.assert_array_equal([row["minute"] for row in sampled], np.arange(len(samples)) * 10)
        np.testing.assert_allclose([[row["observed_speed_m_s"], row["observed_direction_deg"]] for row in sampled],
                                   samples, rtol=0, atol=0.025)


def compare(output, cases, runs, seed):
    rows = [runs[case["regime"], arm] for case in cases for arm in POLICIES]
    by_arm = {arm: [row for row in rows if row["policy"] == arm] for arm in POLICIES}
    means = {arm: {m: float(np.mean([row[m] for row in values])) for m in METRICS}
             for arm, values in by_arm.items()}
    contrasts = {}
    comparisons = [(farm.ARMS[1], farm.ARMS[0]), (farm.BASELINES[1], farm.BASELINES[0]),
                   *((arm, base) for arm in farm.ARMS for base in farm.BASELINES)]
    for arm, base in comparisons:
        contrast = [{m: a[m] - b[m] for m in METRICS} for a, b in zip(by_arm[arm], by_arm[base])]
        contrasts[f"{arm}_vs_{base}"] = {
            "paired_by_wind": [{**delta, "regime": case["regime"]} for case, delta in zip(cases, contrast)],
            "energy_pct": 100 * (means[arm]["energy_kwh"] / means[base]["energy_kwh"] - 1),
            "measured_yaw_difference_deg_per_episode": means[arm]["measured_yaw_deg"] - means[base]["measured_yaw_deg"],
            "joint_wins": sum(d["energy_kwh"] > 0 and d["measured_yaw_deg"] < 0 for d in contrast),
        }
    base = output / "native"
    farm.save_json(base / "comparison.json", {"status": "completed", "distinct_winds": len(cases), "seed": seed,
                                              "per_episode_means": means, "runs": rows, "contrasts": contrasts})
    columns = ("regime", "policy", "seed", *METRICS, "command_envelope_violations",
               "max_abs_measured_yaw_rate_deg_s", "measured_rate_samples_above_0_31_deg_s",
               "measured_heading_samples_above_25_1_deg")
    with (base / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for name, arm in zip(LABELS, POLICIES):
        m = means[arm]
        print(f"{name}: {m['energy_kwh']:.1f} kWh and {m['measured_yaw_deg']:.1f}° measured yaw per episode",
              flush=True)


def batch(output, spec, jobs, threads):
    protocol_hash = frozen_native_protocol(output, spec, threads)
    progress = output / "native" / "progress.json"
    runs = {}
    cases = spec["native_test"]
    tasks = [(case["regime"], arm) for case in cases for arm in POLICIES]
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(run_case, output, regime, arm, threads, protocol_hash): (regime, arm)
                       for regime, arm in tasks}
            farm.save_json(progress, {"status": "running", "pid": os.getpid(), "completed": [], "total": len(tasks)})
            for future in as_completed(futures):
                regime, arm = futures[future]
                runs[regime, arm] = future.result()
                if all((regime, policy) in runs for policy in POLICIES):
                    audit_match(output, regime)
                    farm.save_json(output / "native" / regime / "comparison.json",
                                   [runs[regime, policy] for policy in POLICIES])
                farm.save_json(progress, {"status": "running", "pid": os.getpid(),
                                          "completed": [list(task) for task in runs], "total": len(tasks)})
                print(f"Completed {len(runs)}/{len(tasks)}: {regime}/{arm}", flush=True)
        compare(output, cases, runs, spec["transfer_seed"])
        farm.save_json(progress, {"status": "completed", "completed": len(tasks), "total": len(tasks)})
    except Exception as error:
        farm.save_json(progress, {"status": "failed", "error": str(error),
                                  "completed": [list(task) for task in runs], "total": len(tasks)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=farm.OUT)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--worker", nargs=2, metavar=("REGIME", "POLICY"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.jobs, args.threads) < 1:
        parser.error("Jobs and threads must be positive.")
    output = args.output.resolve()
    spec = farm.read_json(output / "protocol.json")
    if args.worker or args.smoke:
        regime, arm = args.worker or (spec["native_test"][0]["regime"], farm.BASELINES[0])
        worker(output, regime, arm, args.threads, smoke=args.smoke)
        return
    if farm.read_json(output / "floris_comparison.json")["status"] != "completed":
        raise ValueError("Matched FLORIS training must complete first.")
    with (output / "native" / ".native.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batch(output, spec, args.jobs, args.threads)


if __name__ == "__main__":
    main()
