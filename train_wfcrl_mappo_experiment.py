"""Train the matched shared- and difference-reward WFCRL MAPPO policies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import importlib.metadata
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

import counterfactual_wake as farm
import run_wfcrl_reward_fastfarm_45min as ippo_native
import train_wfcrl_reward_experiment as ippo
from run_counterfactual_fastfarm_multiseed import copy_frozen
from run_counterfactual_fastfarm_replay import freeze


OUTPUT = farm.ROOT / "results/wfcrl_mappo_experiment_45min"
UPSTREAM = ippo.paper.BENCHMARK / "algos/baseline_mappo.py"
UPSTREAM_SHA = "ef8bff8037294be8495a8592a2ee10f67fdf24a9c526e1e08743554e19a2885d"
CRITIC_PATCH = farm.ROOT / "scripts/wfcrl_mappo_per_turbine.patch"
RUNNER = Path(__file__).resolve()


def tasks():
    # Start the longer difference-reward runs first to keep parallel workers busy.
    return [(scenario, arm, seed)
            for arm in reversed(farm.ARMS)
            for scenario, seeds in (("constant", ippo.PAPER_SEEDS), ("changing", ippo.CHANGING_SEEDS))
            for seed in seeds]


def patched_trainer(output):
    destination = output / "trainer" / UPSTREAM.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        candidate = Path(temporary) / UPSTREAM.name
        subprocess.run(["patch", "-s", "-F", "0", "-o", str(candidate), str(UPSTREAM), str(CRITIC_PATCH)],
                       check=True)
        if destination.exists() and farm.digest(destination) != farm.digest(candidate):
            raise ValueError(f"Prepared MAPPO source differs from the saved trainer: {destination}")
        if not destination.exists():
            candidate.replace(destination)
    return destination


def prepare(output):
    original = ippo_native.REFERENCE / "protocol.json"
    reference = ippo_native.OUTPUT / "protocol.json"
    spec = farm.read_json(reference)
    if (farm.digest(original) != spec["evaluation_45min"]["archived_training_protocol_sha256"]
            or farm.digest(Path(ippo.__file__)) != spec["workflow_sha256"]
            or farm.digest(UPSTREAM) != UPSTREAM_SHA):
        raise ValueError("The matched IPPO inputs or pinned MAPPO trainer have changed")
    if (ippo.paper.revision(ippo.paper.BENCHMARK) != spec["benchmark_commit"]
            or ippo.paper.revision(farm.ROOT / "external/wfcrl-env") != spec["environment_commit"]):
        raise ValueError("Check out the archived WFCRL benchmark and environment revisions")
    for package in ("floris", "torch"):
        if importlib.metadata.version(package) != spec[package]:
            raise ValueError(f"The matched experiment expects {package} {spec[package]}")

    copy_frozen(ippo_native.REFERENCE / "training_winds.npy", output / "training_winds.npy",
                spec["training_winds_sha256"])
    trainer = patched_trainer(output)
    protocol = {**spec, "algorithm": "MAPPO", "workflow_sha256": farm.digest(RUNNER),
                "critic": "Shared global encoder with one value output per turbine in both reward variants.",
                "critic_targets": "Each output predicts its turbine's own return; reward normalization uses all valid transitions.",
                "matched_ippo_protocol_sha256": farm.digest(reference),
                "patched_trainer_sha256": farm.digest(trainer),
                "trainer_source_sha256": {str(p.relative_to(farm.ROOT)): farm.digest(p)
                                           for p in (UPSTREAM, CRITIC_PATCH, Path(ippo.__file__))}}
    freeze(output / "protocol.json", protocol)
    return protocol


def checkpoint_files(output, scenario, arm, seed):
    directory = output / "training" / scenario / arm / f"seed_{seed}"
    report = farm.read_json(directory / "summary.json")
    if (report["status"] != "completed" or report["algorithm"] != "MAPPO"
            or (report["scenario"], report["arm"], report["seed"]) != (scenario, arm, seed)
            or report["protocol_sha256"] != farm.digest(output / "protocol.json")):
        raise ValueError(f"MAPPO checkpoint belongs to a different training run: {directory}")
    files = sorted(report["checkpoint_sha256"])
    if len(files) != 3 or any(not name.endswith(f".cleanrl_model_{i}") for i, name in enumerate(files)):
        raise ValueError(f"Expected three turbine actor checkpoints: {directory}")
    for name, sha in {**report["checkpoint_sha256"], **report["critic_sha256"]}.items():
        if farm.digest(directory / name) != sha:
            raise ValueError(f"MAPPO checkpoint changed: {directory / name}")
    return [directory / name for name in files]


def load_policy(env, paths):
    import torch
    from baseline_mappo import Agent
    from extractors import VectorExtractor

    observations = VectorExtractor(env.observation_space(env.possible_agents[0]))
    actions = VectorExtractor(env.action_space(env.possible_agents[0]))
    agents = []
    for path in paths:
        agent = Agent(observations.space, actions.space, (64, 64)).eval()
        agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        agents.append(agent)

    @torch.no_grad()
    def action(agent, observation, last_action=None):
        inputs = torch.as_tensor(observations(observation), dtype=torch.float32)
        moves, _, _ = agent.get_action(inputs, deterministic=True)
        return actions.make_dict(moves)

    return agents, action


def floris_environment():
    ippo.configure_python()
    # The FLORIS environment never needs MPI loopback.
    from mpi4py import rc
    rc.initialize = False
    from wfcrl import environments
    return environments


def train_worker(output, item):
    scenario, arm, seed = item
    environments = floris_environment()
    import utils

    protocol = farm.read_json(output / "protocol.json")
    script = output / "trainer" / UPSTREAM.name
    if farm.digest(script) != protocol["patched_trainer_sha256"]:
        raise ValueError("Patched MAPPO trainer changed after the experiment was prepared")
    directory = output / "training" / scenario / arm / f"seed_{seed}"
    os.chdir(directory)
    winds = np.load(output / "training_winds.npy", mmap_mode="r") if scenario == "changing" else None
    validation = [None] if winds is None else protocol["validation"][:1]
    make = environments.make
    hold = None

    def make_training(*args, **kwargs):
        nonlocal hold
        env = make(*args, **kwargs)
        if winds is not None:
            ippo.bind_winds(env, winds, seed)
        if arm == "difference_reward":
            hold = ippo.HoldReward(env.env)
        return env

    def evaluate(env, agents, action):
        if hold is None:
            return float(np.mean(ippo.evaluation_episodes(env, agents, action, validation)))
        with patch.object(hold, "active", False):
            return float(np.mean(ippo.evaluation_episodes(env, agents, action, validation)))

    argv = [str(script), "--seed", str(seed), "--env-id", ippo.paper.ENV_ID,
            "--total-timesteps", str(protocol["requested_steps_per_run"]), "--scenario", "constant",
            "--episode-length", str(ippo.EPISODE_LENGTH), "--num-steps", str(ippo.BATCH_SIZE),
            "--load-coef", "1", "--no-track", "--no-cuda"]
    started = time.monotonic()
    with patch.object(environments, "make", make_training), patch.object(utils, "eval_policies", evaluate), \
            patch.object(sys, "argv", argv):
        namespace = runpy.run_path(str(script), run_name="__main__")
    model = namespace["model_path"]
    actors = [Path(f"{model}_{i}") for i in range(3)]
    critic = Path(f"{model}_critic")
    farm.save_json(directory / "summary.json", {
        "status": "completed", "algorithm": "MAPPO", "scenario": scenario, "arm": arm, "seed": seed,
        "protocol_sha256": farm.digest(output / "protocol.json"), "argv": argv,
        "collected_decisions": namespace["args"].num_iterations * ippo.BATCH_SIZE,
        "counterfactual_solver_queries": hold.queries if hold is not None else 0,
        "wall_seconds": time.monotonic() - started,
        "checkpoint_sha256": {str(path): farm.digest(path) for path in actors},
        "critic_sha256": {str(critic): farm.digest(critic)},
    })


def evaluate_floris(output, protocol):
    environments = floris_environment()
    rows = []
    for scenario, cases in (("constant", [None]), ("changing", protocol["test"])):
        env = environments.make(ippo.paper.ENV_ID, max_num_steps=ippo_native.MINUTES + 1, load_coef=1.0)
        if scenario == "changing":
            ippo.bind_winds(env)
        try:
            for item in (item for item in tasks() if item[0] == scenario):
                _, arm, seed = item
                agents, action = load_policy(env, checkpoint_files(output, *item))
                episodes = ippo.evaluation_episodes(env, agents, action, cases, history=True)
                rows.extend({"training": scenario, "inflow": scenario, "arm": arm, "seed": seed, **row}
                            for row in episodes)
        finally:
            env.close()
    farm.save_json(output / "floris_comparison.json", {
        "status": "completed", "algorithm": "MAPPO", "protocol_sha256": farm.digest(output / "protocol.json"),
        "duration_s": ippo_native.MINUTES * farm.INTERVAL, "decision_interval_s": farm.INTERVAL,
        "yaw_metric": "Commanded yaw target travel", "comparisons": ippo.summarize(rows), "runs": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--jobs", type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--floris-only", action="store_true")
    mode.add_argument("--worker", nargs=3, metavar=("TRAINING", "REWARD", "SEED"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output == farm.ROOT or any(p.resolve() in (output, *output.parents) for p in (
        ippo_native.REFERENCE, ippo_native.OUTPUT, ippo.PAPER_RESULTS,
    )):
        parser.error("Use a separate MAPPO output directory")
    if args.jobs <= 0:
        parser.error("Use at least one training job")
    if args.worker:
        scenario, arm, seed = args.worker
        item = (scenario, arm, int(seed))
        if item not in tasks():
            parser.error(f"Unknown MAPPO training run: {item}")
        train_worker(output, item)
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(output)
        if args.prepare_only:
            print(f"Prepared {len(tasks())} MAPPO training runs in {output}", flush=True)
            return
        if not args.floris_only:
            with patch.object(ippo, "__file__", str(RUNNER)), patch.object(ippo, "checkpoint_files", checkpoint_files), \
                    ThreadPoolExecutor(max_workers=args.jobs) as pool:
                for future in as_completed([pool.submit(ippo.launch, output, item) for item in tasks()]):
                    print("MAPPO training completed:", *future.result(), flush=True)
        evaluate_floris(output, protocol)
        print(f"FLORIS evaluation completed: {output / 'floris_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
