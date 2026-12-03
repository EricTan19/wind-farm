"""Evaluate frozen WFCRL reward policies on matched native FAST.Farm cases."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import counterfactual_wake as farm
import fastfarm_backend as native
import train_wfcrl_reward_experiment as training


PAPER_SCORE_STEPS = training.EPISODE_LENGTH - 1
PAPER_WARMUP = 30       # ceil(25/3) upstream initialization steps, plus the reset step.
REFERENCE = "constant_8ms_270"
LAYOUT = "Dec_Turb3_Row1_Fastfarm"


def coordinates(protocol):
    if protocol.get("layout") == training.ABLAINCOURT_ENV:
        # Import without MPI: the coordinator needs only the published geometry.
        from floris.tools import FlorisInterface
        config = FlorisInterface(str(farm.CONFIG))
        return config.layout_x.tolist(), config.layout_y.tolist()
    return [0, 504, 1008], [0, 0, 0]


def make_tasks(protocol, scopes):
    tasks = []
    if "constant" in scopes:
        tasks.extend(("constant", REFERENCE, arm, seed)
                     for seed in training.PAPER_SEEDS for arm in farm.ARMS)
    if "transfer" in scopes:
        tasks.extend(("constant", case["regime"], arm, seed)
                     for case in protocol["test"] for seed in training.PAPER_SEEDS for arm in farm.ARMS)
    if "changing" in scopes:
        for case in protocol["test"]:
            wind = case["regime"]
            tasks.extend(("changing", wind, arm, seed)
                         for seed in training.CHANGING_SEEDS for arm in farm.ARMS)
            tasks.extend(("changing", wind, arm, -1) for arm in farm.BASELINES)
    return tasks


def plant_protocol(output, threads):
    protocol = farm.read_json(output / "protocol.json")
    ablaincourt = protocol.get("layout") == training.ABLAINCOURT_ENV
    baseline = output / "native_lookup.json"
    if not baseline.exists():
        if ablaincourt:
            from floris.tools import FlorisInterface
            from run_ablaincourt_floris import lookup_table
            table = lookup_table(FlorisInterface(str(farm.CONFIG)))
            table["yaw_offsets"] = np.swapaxes(table["yaw_offsets"], 0, 1).tolist()
        else:
            # The lookup searches the same heading range available to the WFCRL policies.
            with patch.object(farm, "HEADING_LIMIT", 40.0):
                table = farm.build_lookup(farm.FlorisFarm())
        farm.save_json(baseline, table)
    signature = {
        "training_protocol_sha256": farm.digest(output / "protocol.json"),
        "workflow_sha256": farm.digest(Path(__file__)),
        "native_runtime_sha256": farm.digest(native.executable(farm.PREFIX)),
        "controllers": farm.read_json(farm.ROOT / "external/fastfarm-controllers/build.json"),
        "lookup_sha256": farm.digest(baseline),
        "threads_per_worker": threads,
        "layout": "Dec_Ablaincourt_Fastfarm" if ablaincourt else LAYOUT,
        "reference": {"warmup_s": PAPER_WARMUP, "steps": PAPER_SCORE_STEPS, "decision_interval_s": native.DT},
        "changing": {"warmup_s": farm.WARMUP, "duration_s": farm.MINUTES * farm.INTERVAL,
                     "decision_interval_s": farm.INTERVAL},
        "yaw_limits": "WFCRL ±5 degree increment, ±40 degree target, prior-command 10% actuation gate;"
                      " native reference turbine yaw motor, all controllers at matched decision times.",
        "observation": "WFCRL commanded yaw target and causal turbine-local FAST.Farm wind speed/direction."
                       " Lookups use the upstream turbine wind estimate.",
        "wind": "8 m/s and 270 degrees for the reference; the frozen held-out time series for transfer and changing.",
    }
    path = output / "fastfarm_protocol.json"
    if path.exists() and farm.read_json(path) != signature:
        raise ValueError("Saved FAST.Farm inputs differ from the requested protocol")
    if not path.exists():
        farm.save_json(path, signature)
    return protocol


def write_inflow(file, samples, warmup, duration):
    times, winds = training.wind_knots(samples, duration)
    with file.open("w") as handle:
        handle.write("! Time WindSpeed WindDir VertSpeed HorzShear VertPwrLaw VertLinShear Gust\n")
        rows = [(0, *winds[0]), *zip(times + warmup, *winds.T)]
        for time_s, speed, direction in rows:
            handle.write(f"{time_s:g} {speed:.9f} {direction - farm.CENTER:.9f} 0 0 0.2 0 0\n")


def physical_results(simulator, warmup, duration, records, num_turbines=3):
    """Integrate the native disk channels, with the MPI tap retained as an audit."""
    native.wait_for_native_outputs(simulator, warmup + duration, num_turbines=num_turbines)
    frames = [native.read_native_output(simulator / f"FarmInputs/Case.T{i+1}.out")
              for i in range(num_turbines)]
    times = frames[0][0]["Time"]
    for frame, units in frames:
        np.testing.assert_array_equal(frame["Time"], times)
        if (units["GenPwr"], units["YawPzn"], units["YawVzn"]) != ("(kW)", "(deg)", "(deg/s)"):
            raise ValueError("Unexpected units on FAST.Farm output channels")
    cutoff = (times >= warmup - 1e-7) & (times <= warmup + duration + 1e-7)
    time_s = times[cutoff]
    np.testing.assert_allclose([time_s[0], time_s[-1]], [warmup, warmup + duration], atol=1e-7)
    power = np.column_stack([frame["GenPwr"][cutoff] / 1000 for frame, _ in frames])
    yaw = np.column_stack([frame["YawPzn"][cutoff] for frame, _ in frames])
    rate = np.column_stack([frame["YawVzn"][cutoff] for frame, _ in frames])
    if np.any((power < -1e-6) | (power > 5.1)):
        raise ValueError("Unexpected generator power for the 5 MW reference turbine")
    energy_mwh = np.trapz(power, time_s, axis=0) / 3600
    scored = [record for record in records if record["native_time_s"] >= warmup]
    observed_time = [record["native_time_s"] for record in scored]
    mpi_power = np.array([[record[f"turbine_{i+1}_power_mw"] for i in range(num_turbines)] for record in scored])
    disk_power_at_mpi_times = np.column_stack(
        [np.interp(observed_time, time_s, power[:, i]) for i in range(num_turbines)])
    return {
        "energy_mwh": float(energy_mwh.sum()),
        "mean_turbine_power_mw": (energy_mwh * 3600 / duration).tolist(),
        "actual_yaw_travel_deg": np.abs(np.diff(yaw, axis=0)).sum(axis=0).tolist(),
        "max_abs_measured_yaw_rate_deg_s": float(np.abs(rate).max()),
        "native_vs_mpi_power_max_abs_error_mw": float(np.abs(mpi_power - disk_power_at_mpi_times).max()),
        "energy_integration": "Trapezoid of native GenPwr at 0.1 s, excluding warmup.",
    }


def lookup_action(output, arm, heading, speed, native_direction):
    compass_direction = float((2 * farm.CENTER - native_direction) % 360)
    goal = np.full_like(heading, farm.CENTER - compass_direction)
    if arm == "floris_lookup":
        table = farm.read_json(output / "native_lookup.json")
        i = np.abs(np.array(table["speeds"]) - speed).argmin()
        j = np.abs(np.array(table["directions"]) - compass_direction).argmin()
        goal += np.asarray(table["yaw_offsets"])[i, j]
    return goal - heading


def task_folder(output, item):
    scenario, wind, arm, seed = item
    return output / "native" / scenario / wind / arm / (f"seed_{seed}" if seed >= 0 else "table")


def inputs_signature(output, item):
    scenario, wind, arm, seed = item
    protocol = farm.read_json(output / "protocol.json")
    training_output = Path(protocol.get("training_directory", output))
    checkpoints = (training.checkpoint_files(training_output, scenario, arm, seed)
                   if arm in farm.ARMS else [])
    return {
        "case": list(item),
        "native_protocol_sha256": farm.digest(output / "fastfarm_protocol.json"),
        "checkpoint_sha256": {str(path): farm.digest(path) for path in checkpoints},
        "inflow": ([list(training.CONSTANT_WIND)] if wind == REFERENCE
                   else next(row["samples"] for row in protocol["test"] if row["regime"] == wind)),
    }


def worker(output, item, threads, smoke=False):
    os.environ.update(native.native_environment(farm.PREFIX, threads))
    training.configure_python()
    from mpi4py import MPI
    from wfcrl import environments
    from wfcrl.interface import FastFarmInterface

    class PatientFastFarmInterface(FastFarmInterface):
        def _wait_for_sim_output(self):
            while not self._comm.Iprobe(source=self._target_process_rank, tag=self.MEASURES_TAG):
                time.sleep(0.002)
            return super()._wait_for_sim_output()

    scenario, wind, arm, seed = item
    signature = inputs_signature(output, item)
    protocol = farm.read_json(output / "protocol.json")
    layout = coordinates(protocol)
    num_turbines = len(layout[0])
    reference = wind == REFERENCE
    warmup = PAPER_WARMUP if reference or smoke else farm.WARMUP
    duration = 60 if smoke else PAPER_SCORE_STEPS * native.DT if reference else farm.MINUTES * farm.INTERVAL
    interval = native.DT if reference else farm.INTERVAL
    interval_frames = round(interval / native.DT)
    initial_frames = round(warmup / native.DT)
    total_frames = round((warmup + duration) / native.DT)
    folder = (output / "smoke" / scenario / wind / arm if smoke else task_folder(output, item))
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(folder)
    if arm in farm.ARMS:
        shape_env = environments.make(protocol.get("layout", training.paper.ENV_ID),
                                      max_num_steps=training.EPISODE_LENGTH, load_coef=1.0)
        agents, policy = training.load_policy(shape_env, list(map(Path, signature["checkpoint_sha256"])))
        shape_env.close()
    inflow = folder / "direction.wnd"
    samples = signature["inflow"][:1] if smoke else signature["inflow"]
    write_inflow(inflow, samples, warmup, duration)
    filename, simulator = native.prepare_case(folder, total_frames, inflow, layout)
    interface = PatientFastFarmInterface(num_turbines=num_turbines, fstf_file=str(filename), max_iter=total_frames,
                                         fast_farm_executable=str(native.executable(farm.PREFIX)),
                                         default_avg_window=1)
    started = time.monotonic()
    heading = np.zeros(num_turbines, dtype=np.float32)
    command_budget = np.zeros_like(heading)
    commanded_travel = 0.0
    step_count = 0
    records = []
    scores = []
    observed_speed = observed_direction = None
    try:
        interface.init()
        for frame in range(total_frames):
            scoring_frame = frame - initial_frames
            if scoring_frame >= 0 and scoring_frame % interval_frames == 0:
                step_count += 1
                speed = np.clip(observed_speed, 3, 28)
                direction = np.clip(observed_direction, 0, 360)
                if arm in farm.ARMS:
                    change = np.asarray([policy(agent, {"yaw": heading[i], "wind_speed": speed[i],
                                                        "wind_direction": direction[i]})["yaw"][0]
                                         for i, agent in enumerate(agents)], dtype=np.float32)
                else:
                    change = lookup_action(output, arm, heading, speed[0], direction[0])
                change = np.asarray(np.clip(change, -5, 5), dtype=np.float32)
                change[command_budget / (0.3 * step_count * interval) >= 0.1] = 0.0
                target = np.clip(heading + change, -40, 40)
                command_budget += np.abs(change)
                commanded_travel += float(np.abs(target - heading).sum())
                heading = target
            previous_freewind = float(observed_speed.max()) if scoring_frame >= 0 else None
            finished = interface.update_command(yaw=heading)
            observed_speed = interface.get_measure("wind_speed").copy()
            observed_direction = interface.get_measure("wind_direction").copy()
            powers = interface.avg_powers()
            time_s = (frame + 1) * native.DT
            records.append({"native_time_s": time_s,
                            **{f"turbine_{i+1}_power_mw": float(power) / 1e6
                               for i, power in enumerate(powers)}})
            if reference and scoring_frame >= 0:
                loads = interface.get_measure("load")
                scores.append(float(powers.mean() / 1e3 / np.clip(previous_freewind, 3, 28) ** 3
                                    - np.abs(loads).mean() / 1e7))
            if frame % 20 == 0:
                farm.save_json(folder / "progress.json", {
                    "status": "running", "native_time_s": time_s, "total_time_s": total_frames * native.DT,
                    "wall_seconds": time.monotonic() - started,
                })
            if finished != (frame == total_frames - 1):
                raise RuntimeError("FAST.Farm stopped at an unexpected exchange")
    except BaseException:
        import traceback
        traceback.print_exc()
        if not MPI.Is_finalized():
            MPI.COMM_WORLD.Abort(1)
        raise
    else:
        if not MPI.Is_finalized():
            MPI.Finalize()
    farm.save_json(folder / "controller_trace.json", records)
    metrics = physical_results(simulator, warmup, duration, records, num_turbines)
    farm.save_json(folder / "summary.json", {
        "status": "completed", "inputs": signature, "training": scenario, "arm": arm,
        "wind": wind, "inflow": "constant" if reference else "changing", "seed": seed,
        "warmup_s": warmup, "duration_s": duration, "decision_interval_s": interval,
        "energy_kwh": metrics["energy_mwh"] * 1000,
        "yaw_travel_deg": sum(metrics["actual_yaw_travel_deg"]), "commanded_yaw_deg": commanded_travel,
        "wall_seconds": time.monotonic() - started,
        **({"score": float(sum(scores))} if scores else {}),
        **metrics,
    })
    farm.save_json(folder / "progress.json", {"status": "completed"})


def launch(output, item, threads):
    folder = task_folder(output, item)
    summary = folder / "summary.json"
    if summary.exists():
        result = farm.read_json(summary)
        if result["inputs"] != inputs_signature(output, item):
            raise RuntimeError(f"Cached FAST.Farm run has different inputs: {folder}")
        return result
    if folder.exists():
        folder.rename(folder.with_name(f"{folder.name}_partial_{time.time_ns()}"))
    folder.mkdir(parents=True)
    with (folder / "console.log").open("w") as handle:
        subprocess.run([sys.executable, "-u", __file__, "--output", str(output), "--threads", str(threads),
                        "--worker", *map(str, item)], stdout=handle, stderr=subprocess.STDOUT,
                       env=native.native_environment(farm.PREFIX, threads), check=True)
    return farm.read_json(summary)


def collect_delegated_case(output, item):
    """Wait for an imported result when another machine owns this case."""
    manifest = output / "delegated_cases.json"
    inbox = task_folder(output / ".delegated-results", item) / "summary.json"
    waiting = False
    while manifest.is_file() and list(item) in farm.read_json(manifest):
        if inbox.is_file():
            result = farm.read_json(inbox)
            if result["status"] != "completed" or result["inputs"] != inputs_signature(output, item):
                raise ValueError(f"Delegated result has different inputs: {inbox}")
            farm.save_json(task_folder(output, item) / "summary.json", result)
            return True
        if not waiting:
            print(f"Waiting for delegated FAST.Farm result: {item}", flush=True)
            waiting = True
        time.sleep(10)
    return False


def paired_differences(rows):
    index = {(r["training"], r["wind"], r["arm"], r["seed"]): r for r in rows}
    differences = []
    for scenario, wind, arm, seed in sorted(index):
        if arm != farm.ARMS[1]:
            continue
        row = index[scenario, wind, arm, seed]
        for baseline in (farm.ARMS[0], *farm.BASELINES):
            control = index.get((scenario, wind, baseline, seed if baseline in farm.ARMS else -1))
            if control is not None:
                differences.append({"training": scenario, "inflow": row["inflow"], "wind": wind, "seed": seed,
                                    "comparison": baseline,
                                    **{metric: row[metric] - control[metric]
                                       for metric in ("energy_kwh", "yaw_travel_deg")}})
    return differences


def run_all(output, tasks, jobs, threads, suffix, wait_for_training):
    remaining = list(tasks)
    active = {}
    reports = []
    failures = {}
    report_path = output / f"fastfarm_comparison{suffix}.json"

    def save_report():
        ordered = sorted(reports, key=lambda row: (
            row["training"], row["wind"], row["arm"], row["seed"]))
        status = "completed" if len(reports) == len(tasks) else "running" if remaining or active else "failed"
        farm.save_json(report_path, {
            "status": status, "completed_rollouts": len(reports), "planned_rollouts": len(tasks),
            "failures": list(failures.values()),
            "comparisons": training.summarize(ordered),
            "paired_differences": paired_differences(ordered), "runs": ordered,
        })

    save_report()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while remaining or active:
            for task in list(remaining):
                if len(active) == jobs:
                    break
                try:
                    inputs_signature(output, task)
                except FileNotFoundError:
                    if wait_for_training:
                        continue
                    raise
                remaining.remove(task)
                active[pool.submit(launch, output, task, threads)] = task
            if not active:
                time.sleep(10)
                continue
            done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                task = active.pop(future)
                try:
                    row = future.result()
                except subprocess.CalledProcessError as error:
                    if task in failures:
                        failures[task]["error"] = str(error)
                        continue
                    failures[task] = {"case": list(task), "error": str(error),
                                      "folder": str(task_folder(output, task))}
                    remaining.append(task)
                    print("Retrying FAST.Farm after a failed rollout:", *task, flush=True)
                    continue
                failures.pop(task, None)
                reports.append(row)
                print(f"FAST.Farm completed {len(reports)}/{len(tasks)}:",
                      row["training"], row["wind"], row["arm"], row["seed"], flush=True)
            if done:
                save_report()
    if failures:
        raise RuntimeError(f"{len(failures)} FAST.Farm rollouts failed; see {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=training.OUTPUT)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--scopes", choices=("constant", "transfer", "changing"), nargs="+",
                        default=["constant", "transfer", "changing"])
    parser.add_argument("--worker", nargs=4, metavar=("TRAINING", "WIND", "ARM", "SEED"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-training", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        scenario, wind, arm, seed = args.worker
        item = (scenario, wind, arm, int(seed))
        if args.smoke or not collect_delegated_case(output, item):
            worker(output, item, args.threads, args.smoke)
        return
    if min(args.jobs, args.threads) < 1:
        parser.error("Use a positive number of jobs and threads")
    protocol = plant_protocol(output, args.threads)
    if args.prepare_only:
        return
    tasks = make_tasks(protocol, args.scopes)
    if args.smoke:
        worker(output, ("constant", REFERENCE, farm.ARMS[0], 0), args.threads, smoke=True)
        return
    suffix = "" if set(args.scopes) == {"constant", "changing", "transfer"} else "_" + "_".join(sorted(args.scopes))
    run_all(output, tasks, args.jobs, args.threads, suffix, args.wait_for_training)


if __name__ == "__main__":
    main()
