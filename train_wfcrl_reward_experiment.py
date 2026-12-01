"""Run matched reward experiments with the upstream WFCRL IPPO trainer."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timedelta
import importlib.metadata
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import counterfactual_wake as farm
import reproduce_paper as paper


OUTPUT = farm.ROOT / "results/wfcrl_reward_experiment"
ABLAINCOURT_OUTPUT = farm.ROOT / "results/ablaincourt/wfcrl_reward_experiment"
ABLAINCOURT_ENV = "Dec_Ablaincourt_Floris"
PAPER_RESULTS = farm.ROOT / "results/paper_ippo"
EPISODE_LENGTH = 150
TRAINING_STEPS = 200_000
BATCH_SIZE = 2048
CONSTANT_WIND = (8.0, 270.0)
PAPER_SEEDS = tuple(range(5))
CHANGING_SEEDS = tuple(range(3))


def configure_python():
    for key, value in {
        "MPLCONFIGDIR": str(farm.ROOT / ".cache/matplotlib"),
        "XDG_CACHE_HOME": str(farm.ROOT / ".cache"),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }.items():
        os.environ.setdefault(key, value)
    if str(paper.BENCHMARK / "algos") not in sys.path:
        sys.path.insert(0, str(paper.BENCHMARK / "algos"))
    import torch

    torch.set_num_threads(1)


def checkpoint_files(output, scenario, arm, seed):
    if scenario == "constant" and arm == farm.ARMS[0]:
        if farm.read_json(output / "protocol.json").get("layout", paper.ENV_ID) == paper.ENV_ID:
            return [next((PAPER_RESULTS / f"seed_{seed}/runs").glob(f"*/*model_{i}")) for i in range(3)]
    directory = output / "training" / scenario / arm / f"seed_{seed}"
    report = farm.read_json(directory / "summary.json")
    paths = [directory / path for path in report["checkpoint_sha256"]]
    if any(farm.digest(path) != report["checkpoint_sha256"][str(path.relative_to(directory))]
           for path in paths):
        raise ValueError(f"Checkpoint changed in {directory}")
    return paths


def make_experiment_winds():
    """Use separated calendar splits and 150 consecutive minutes for WFCRL training."""
    with farm.DATA.open(newline="") as handle:
        rows = sorted((datetime.fromisoformat(row["_id"]), float(row["ws"]),
                       (float(row["wd"]) + 60) % 360) for row in csv.DictReader(handle))
    count = EPISODE_LENGTH // 10
    block_span = timedelta(minutes=10 * (count - 1))
    training, validation = [], []
    for index in range(len(rows) - count + 1):
        start = rows[index][0]
        end = rows[index + count - 1][0]
        if end - start != block_span or start.year != end.year or start.year > 2018:
            continue
        block = rows[index:index + count]
        if any(row[0] != start + timedelta(minutes=10 * offset) for offset, row in enumerate(block)):
            continue
        samples = np.asarray([row[1:] for row in block])
        speed, direction = samples.T
        if (speed.min() < 5 or speed.max() > 13 or direction.min() < 255
                or direction.max() > 285 or np.ptp(direction) < 4):
            continue
        regime = ("crosses_270" if direction.min() < 270 < direction.max()
                  else "above_270" if direction.min() >= 270 else "below_270")
        entry = {"start": start.isoformat(), "regime": regime, "samples": samples.tolist()}
        (training if start.year < 2018 else validation).append(entry)
    return training, farm.select_winds(validation, 4), farm.select_winds(farm.wind_groups()["test"], 1)


def wind_knots(samples, duration):
    """SMARTEOLE records are ten minutes apart, with a one-minute transition."""
    times = [0]
    values = [samples[0]]
    for index in range(1, len(samples)):
        time_s = 600 * index
        times.extend([time_s - farm.INTERVAL, time_s])
        values.extend([samples[index - 1], samples[index]])
    if times[-1] >= duration:
        raise ValueError("The episode ends before its last wind record")
    return np.asarray(times + [duration]), np.asarray(values + [samples[-1]])


def wind_profile(case, count):
    times, values = wind_knots(case["samples"], count * farm.INTERVAL)
    return np.column_stack([np.interp(np.arange(count) * farm.INTERVAL, times, column)
                            for column in values.T])


def prepare(output, timesteps, env_id=paper.ENV_ID):
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "requested_steps_per_run": timesteps,
        "collected_decisions_per_run": timesteps // BATCH_SIZE * BATCH_SIZE,
        "episode_length_including_reset": EPISODE_LENGTH,
        "control_interval_s": farm.INTERVAL,
        "constant_wind": CONSTANT_WIND,
        "constant_seeds": PAPER_SEEDS,
        "changing_seeds": CHANGING_SEEDS,
        "workflow_sha256": farm.digest(Path(__file__)),
        "benchmark_commit": paper.revision(paper.BENCHMARK),
        "environment_commit": paper.revision(farm.ROOT / "external/wfcrl-env"),
        "wind_data_sha256": farm.digest(farm.DATA),
        "floris": importlib.metadata.version("floris"),
        "torch": importlib.metadata.version("torch"),
        "reward": "Unmodified WFCRL shared reward, minus unilateral hold reward in the difference arm.",
        "hold": "Previous feasible yaw target, with the other applied targets and same post-action wind fixed.",
        "wind": "SMARTEOLE rotated +60 degrees. Pre-2018 training, 2018 validation, 2019–2020 test.",
        "train_wind_windows": "Sampled by a separate seed-specific generator, independent of policy actions.",
    }
    if env_id != paper.ENV_ID:
        settings["layout"] = env_id
    protocol = output / "protocol.json"
    arrays = output / "training_winds.npy"
    if protocol.exists():
        existing = farm.read_json(protocol)
        if (existing.get("layout", paper.ENV_ID) != env_id
                or any(existing.get(key) != value for key, value in
                {**settings, "constant_wind": list(CONSTANT_WIND), "constant_seeds": list(PAPER_SEEDS),
                 "changing_seeds": list(CHANGING_SEEDS)}.items())
                or farm.digest(arrays) != existing["training_winds_sha256"]):
            raise ValueError("The existing output has a different training protocol or modified winds")
        return existing
    training, validation, test = make_experiment_winds()
    np.save(arrays, np.asarray([wind_profile(row, EPISODE_LENGTH) for row in training]))
    protocol_data = {**settings, "training_winds_sha256": farm.digest(arrays),
                     "training_windows": len(training), "validation": validation, "test": test}
    farm.save_json(protocol, protocol_data)
    return protocol_data


def set_episode_wind(interface, values):
    # WFCRL consumes the first inflow in init, then one per interface step.
    samples = np.concatenate((values[:1], values), axis=0)
    interface._make_wind_generator = lambda *args: iter(samples)


class HoldReward:
    """Score the alternate yaw targets on a separate copy of the FLORIS solver."""

    def __init__(self, env):
        self.env = env
        self.solver = env.mdp.interface.fi.copy()
        self.active = True
        self.queries = 0
        self.solver_inflow = None
        original_step = env.step

        def step(action):
            if not self.active or action is None or not env._agent_selector.is_last():
                return original_step(action)
            state = env.state()
            previous = state["yaw"].copy()
            wind_normalizer = state["freewind_measurements"][0] ** 3
            original_step(action)
            actual = env.state()["yaw"]
            changed = np.flatnonzero(previous != actual)
            hold = self.counterfactuals(previous, actual, changed, wind_normalizer)
            for index, agent in enumerate(env.possible_agents):
                common = env.rewards[agent]
                baseline = hold.get(index, common)
                env.rewards[agent] = common - baseline
                env._cumulative_rewards[agent] = env._cumulative_rewards[agent] - baseline

        env.step = step

    def counterfactuals(self, previous, actual, changed, wind_normalizer):
        if not len(changed):
            return {}
        self.queries += len(changed)
        yaw = np.tile(actual, (len(changed), 1))
        yaw[np.arange(len(changed)), changed] = previous[changed]
        speed, direction = map(float, self.env.state()["freewind_measurements"])
        inflow = (speed, direction, len(changed))
        if inflow != self.solver_inflow:
            self.solver.reinitialize(wind_speeds=[speed] * len(changed),
                                     wind_directions=[direction] * len(changed), time_series=True)
            self.solver_inflow = inflow
        self.solver.calculate_wake(yaw_angles=yaw[:, None, :])
        power = self.solver.get_turbine_powers().reshape(len(changed), -1).mean(axis=1) / 1e3
        flow = self.solver.floris.flow_field
        turbulence = flow.turbulence_intensity_field.reshape(len(changed), -1)
        variability = [velocity.std(axis=(3, 4)).reshape(len(changed), -1)
                       for velocity in (flow.u, flow.v, flow.w)]
        load = (turbulence.mean(axis=1) + sum(field.mean(axis=1) for field in variability)) / 4
        score = power / wind_normalizer - self.env.load_coef * load
        return dict(zip(changed, score))


def evaluation_episodes(env, agents, action, cases, history=False):
    from utils import multi_agent_step_routine

    results = []
    for case in cases:
        options = dict(zip(("wind_speed", "wind_direction"), CONSTANT_WIND))
        if case is not None:
            options["episode_wind"] = wind_profile(case, env.max_num_steps)
        env.reset(options=options)
        returns = multi_agent_step_routine(env, agents, action)
        score = float(np.asarray(next(iter(returns.values()))).item())
        if not history:
            results.append(score)
            continue
        power = np.column_stack([env.history[a]["power"] for a in env.possible_agents])
        yaw = np.column_stack([[row["yaw"] for row in env.history[a]["observation"]]
                               for a in env.possible_agents])
        if len(power) != env.max_num_steps - 1 or len(yaw) != len(power) + 1:
            raise RuntimeError("Unexpected WFCRL evaluation horizon")
        results.append({"wind": case["regime"] if case else "constant", "score": score,
                        "energy_kwh": float(power.sum() * env.farm_case.dt / 3.6),
                        "yaw_travel_deg": float(np.abs(np.diff(yaw, axis=0)).sum()),
                        "final_yaw_deg": yaw[-1].tolist()})
    return results


def bind_winds(env, training_winds=None, seed=0):
    original_reset = env.reset
    sampler = np.random.default_rng(seed)

    def reset(rng_seed=None, options=None, **kwargs):
        values = (options or {}).get("episode_wind")
        if values is None and training_winds is not None:
            values = training_winds[sampler.integers(len(training_winds))]
        if values is not None:
            set_episode_wind(env.mdp.interface, values)
        return original_reset(seed=rng_seed, options=options, **kwargs)

    env.reset = reset


def load_policy(env, paths):
    import torch
    from baseline_ippo import Agent
    from extractors import VectorExtractor

    if len(paths) != env.num_turbines:
        raise ValueError(f"Expected {env.num_turbines} actor checkpoints, got {len(paths)}")
    obs = VectorExtractor(env.observation_space(env.possible_agents[0]))
    actions = VectorExtractor(env.action_space(env.possible_agents[0]))
    agents = []
    for path in paths:
        agent = Agent(obs.space, actions.space, (64, 64)).eval()
        agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        agents.append(agent)

    @torch.no_grad()
    def action(agent, observation, last_action=None):
        moves, *_ = agent.get_action_and_value(torch.as_tensor(obs(observation), dtype=torch.float32),
                                               deterministic=True)
        return actions.make_dict(moves)

    return agents, action


def train_worker(output, scenario, arm, seed):
    configure_python()
    # FLORIS runs in-process and never uses MPI. Avoid initializing MPICH/OFI.
    from mpi4py import rc
    rc.initialize = False
    from wfcrl import environments
    import utils

    protocol = farm.read_json(output / "protocol.json")
    directory = output / "training" / scenario / arm / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    make = environments.make
    winds = np.load(output / "training_winds.npy", mmap_mode="r") if scenario == "changing" else None
    reward = None
    validation = [None] if winds is None else protocol["validation"][:1]

    def make_training(*args, **kwargs):
        nonlocal reward
        env = make(*args, **kwargs)
        if winds is not None:
            bind_winds(env, winds, seed)
        if arm == "difference_reward":
            reward = HoldReward(env.env)
        return env

    def evaluate(env, agents, action):
        if reward is not None:
            reward.active = False
        try:
            return float(np.mean(evaluation_episodes(env, agents, action, validation)))
        finally:
            if reward is not None:
                reward.active = True

    script = paper.BENCHMARK / "algos/baseline_ippo.py"
    argv = [str(script), "--seed", str(seed), "--env-id", protocol.get("layout", paper.ENV_ID),
            "--total-timesteps", str(protocol["requested_steps_per_run"]), "--scenario", "constant",
            "--episode-length", str(EPISODE_LENGTH), "--num-steps", str(BATCH_SIZE),
            "--load-coef", "1", "--no-track", "--no-cuda"]
    started = time.monotonic()
    with patch.object(environments, "make", make_training), patch.object(utils, "eval_policies", evaluate):
        with patch.object(sys, "argv", argv):
            namespace = runpy.run_path(str(script), run_name="__main__")

    count = namespace["env"].num_turbines
    model_path = namespace["model_path"]
    checkpoints = [Path(f"{model_path}_{index}") for index in range(count)]
    if not all(path.is_file() for path in checkpoints):
        raise RuntimeError(f"Expected {count} actor checkpoints in {directory}")
    farm.save_json(directory / "summary.json", {
        "status": "completed", "scenario": scenario, "arm": arm, "seed": seed,
        "protocol_sha256": farm.digest(output / "protocol.json"), "argv": argv,
        "collected_decisions": namespace["args"].num_iterations * BATCH_SIZE,
        "counterfactual_solver_queries": reward.queries if reward is not None else 0,
        "wall_seconds": time.monotonic() - started,
        "checkpoint_sha256": {str(path): farm.digest(path) for path in checkpoints},
    })


def evaluate_floris(output):
    configure_python()
    from mpi4py import rc
    rc.initialize = False
    from wfcrl import environments

    protocol = farm.read_json(output / "protocol.json")
    env_id = protocol.get("layout", paper.ENV_ID)
    results = []
    for scenario, cases, seeds, length in (
        ("constant", [None], PAPER_SEEDS, EPISODE_LENGTH),
        ("changing", protocol["test"], CHANGING_SEEDS, farm.MINUTES + 1),
    ):
        # For a 30-minute test the final action uses the last held wind sample at minute 30.
        env = environments.make(env_id, max_num_steps=length, load_coef=1.0)
        if scenario == "changing":
            bind_winds(env)
        for seed in seeds:
            for arm in farm.ARMS:
                paths = checkpoint_files(output, scenario, arm, seed)
                agents, action = load_policy(env, paths)
                episodes = evaluation_episodes(env, agents, action, cases, history=True)
                results.extend({"training": scenario, "arm": arm, "seed": seed, **row}
                               for row in episodes)
        env.close()
    constant_shared = [r["score"] for r in results if r["training"] == "constant"
                       and r["arm"] == farm.ARMS[0]]
    if env_id == paper.ENV_ID:
        expected = [row["score"] for row in farm.read_json(PAPER_RESULTS / "comparison.json")["results"]]
        np.testing.assert_allclose(constant_shared, expected, rtol=0, atol=1e-8)
    farm.save_json(output / "floris_comparison.json", {
        "status": "completed", "layout": env_id, "runs": results, "comparisons": summarize(results),
    })


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["training"], row.get("inflow", ""), row["arm"]), []).append(row)
    return [{"training": group[0], "inflow": group[1], "arm": group[2], "runs": len(values),
             **{metric: float(np.mean([row[metric] for row in values])) for metric in
                ("energy_kwh", "yaw_travel_deg")},
             **({"score": float(np.mean([row["score"] for row in values]))}
                if "score" in values[0] else {})} for group, values in sorted(groups.items())]


def launch(output, item):
    scenario, arm, seed = item
    directory = output / "training" / scenario / arm / f"seed_{seed}"
    if (directory / "summary.json").exists():
        report = farm.read_json(directory / "summary.json")
        if report["protocol_sha256"] != farm.digest(output / "protocol.json"):
            raise RuntimeError(f"Completed run belongs to a different protocol: {directory}")
        checkpoint_files(output, scenario, arm, seed)
        return item
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "console.log").open("w") as handle:
        subprocess.run([sys.executable, __file__, "--output", str(output), "--worker",
                        scenario, arm, str(seed)], stdout=handle, stderr=subprocess.STDOUT, check=True)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["Turb3_Row1", "Ablaincourt"], default="Turb3_Row1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timesteps", type=int, default=TRAINING_STEPS)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--worker", nargs=3, metavar=("SCENARIO", "ARM", "SEED"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--floris-only", action="store_true")
    args = parser.parse_args()
    ablaincourt = args.layout == "Ablaincourt"
    output = (args.output or (ABLAINCOURT_OUTPUT if ablaincourt else OUTPUT)).resolve()
    if args.worker:
        scenario, arm, seed = args.worker
        train_worker(output, scenario, arm, int(seed))
        return
    if args.timesteps < BATCH_SIZE or args.jobs < 1:
        parser.error("Training requires at least one batch and a positive worker count")
    prepare(output, args.timesteps, ABLAINCOURT_ENV if ablaincourt else paper.ENV_ID)
    if args.prepare_only:
        return
    if not args.floris_only:
        constant_arms = farm.ARMS if ablaincourt else (farm.ARMS[1],)
        tasks = [("constant", arm, seed) for seed in PAPER_SEEDS for arm in constant_arms]
        tasks += [("changing", arm, seed) for seed in CHANGING_SEEDS for arm in farm.ARMS]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for future in as_completed([pool.submit(launch, output, item) for item in tasks]):
                print("Training completed:", *future.result(), flush=True)
    evaluate_floris(output)
    print("FLORIS evaluation completed:", output / "floris_comparison.json", flush=True)


if __name__ == "__main__":
    main()
