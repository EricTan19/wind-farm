"""Run the authors' unmodified IPPO code and evaluate final models for Table 7."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "external/wfcrl-benchmark"
ENV_ID = "Dec_Turb3_Row1_Floris"
PAPER_MEAN, PAPER_STD = 239.5, 2.4


def revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"],
                                   text=True).strip()


def evaluate(namespace, output):
    import numpy as np
    import torch

    env, agents = namespace["env"], namespace["agents"]
    for agent in agents:
        agent.eval()
    with torch.no_grad():
        score = float(namespace["evaluate"](env, agents))
    powers = np.column_stack([env.history[a]["power"] for a in env.possible_agents])
    loads = np.stack([env.history[a]["load"] for a in env.possible_agents], axis=1)
    yaws = np.column_stack([
        np.array([obs["yaw"] for obs in env.history[a]["observation"]])
        for a in env.possible_agents])
    rewards = np.asarray(env.history[env.possible_agents[0]]["reward"]).reshape(-1)
    power_terms = powers.mean(axis=1) * 1000 / 8 ** 3
    load_terms = np.abs(loads).mean(axis=(1, 2))
    np.testing.assert_allclose(score, (power_terms - load_terms).sum(), atol=1e-5)
    np.testing.assert_allclose(score, rewards.sum(), atol=1e-5)
    np.testing.assert_equal(len(powers), 149)
    with (output / "evaluation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["interval", "farm_power_mw", "reward_power_term", "reward_load_term"]
                        + [f"turbine_{i+1}_yaw_deg" for i in range(env.num_turbines)])
        for i in range(len(powers)):
            writer.writerow([i, powers[i].sum(), power_terms[i], load_terms[i], *yaws[i+1]])
    return {
        "score": score,
        "reward_power_sum": float(power_terms.sum()),
        "reward_load_penalty_sum": float(load_terms.sum()),
        "mean_farm_power_mw": float(powers.sum(axis=1).mean()),
        "energy_mwh": float(powers.sum() * env.farm_case.dt / 3600),
        "physical_control_intervals": len(powers),
        "final_yaw_deg": np.asarray(env.state()["yaw"]).tolist(),
        "max_abs_yaw_deg": float(np.abs(yaws).max()),
        "yaw_target_travel_deg": float(np.abs(np.diff(yaws, axis=0)).sum()),
    }


def worker(seed, timesteps, output):
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(ROOT / ".cache")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(BENCHMARK / "algos"))
    script = BENCHMARK / "algos/baseline_ippo.py"
    argv = [str(script), "--seed", str(seed), "--env-id", ENV_ID,
            "--total-timesteps", str(timesteps), "--scenario", "constant",
            "--episode-length", "150", "--num-steps", "2048", "--load-coef", "1",
            "--no-track", "--no-cuda"]
    metadata = {
        "seed": seed, "requested_training_steps": timesteps,
        "expected_training_action_rounds": timesteps // 2048 * 2048,
        "benchmark_commit": revision(BENCHMARK),
        "environment_commit": revision(ROOT / "external/wfcrl-env"),
        "argv": argv, "torch_threads": 1,
        "versions": {name: importlib.metadata.version(name) for name in
                     ["torch", "numpy", "FLORIS", "gymnasium", "pettingzoo", "tyro", "tensorboard"]},
        "paper_target": {"table": 7, "mean": PAPER_MEAN, "std": PAPER_STD, "seeds": 5},
        "protocol": "Unmodified upstream IPPO; deterministic final policy; 8 m/s, 270 degrees; load_coef=1; upstream 150-step horizon including reset.",
        "execution_changes": ["CPU with one Torch thread", "online tracking disabled", "isolated output directory", "additional final deterministic evaluation"],
    }
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    os.chdir(output)
    sys.argv = argv
    started = time.perf_counter()
    namespace = runpy.run_path(str(script), run_name="__main__")
    result = evaluate(namespace, output)
    result.update(metadata)
    result["upstream_global_step"] = int(namespace["global_step"])
    result["completed_training_action_rounds"] = int(namespace["args"].num_iterations * namespace["args"].num_steps)
    result["global_step_note"] = "Upstream global_step also counts terminal agent cycles; optimizer batches count nonterminal action rounds."
    result["wall_seconds"] = time.perf_counter() - started
    result["status"] = "full_training_budget" if timesteps == 200000 else "pipeline_smoke_test"
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def run_seed(seed, args, output):
    destination = output / f"seed_{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    summary = destination / "summary.json"
    if summary.exists():
        cached = json.loads(summary.read_text())
        if cached["requested_training_steps"] != args.timesteps:
            raise RuntimeError("Output contains a different training budget; use another --output")
        return cached
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--seeds", str(seed),
               "--timesteps", str(args.timesteps), "--output", str(destination)]
    with (destination / "console.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if result.returncode:
        raise RuntimeError(f"Seed {seed} failed; see {destination / 'console.log'}")
    return json.loads(summary.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=200000)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "results/paper_ippo")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timesteps < 2048 or args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least 2048 timesteps, positive jobs, and unique seeds")
    output = args.output.resolve()
    if args.worker:
        if len(args.seeds) != 1:
            parser.error("A worker accepts exactly one seed")
        worker(args.seeds[0], args.timesteps, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    results = []
    print(f"Running {len(args.seeds)} seeds, {args.timesteps} requested steps each, {args.jobs} concurrent jobs", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_seed, seed, args, output) for seed in args.seeds]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"Seed {result['seed']}: score={result['score']:.6f}, wall={result['wall_seconds']:.1f}s", flush=True)
    import numpy as np
    scores = np.array([r["score"] for r in results])
    report = {
        "paper_mean": PAPER_MEAN, "paper_std": PAPER_STD,
        "seeds": sorted(r["seed"] for r in results),
        "mean": float(scores.mean()),
        "population_std": float(scores.std(ddof=0)),
        "sample_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
        "relative_mean_difference_percent": float((scores.mean()/PAPER_MEAN-1)*100),
        "complete_five_seed_budget": len(results) == 5 and args.timesteps == 200000,
        "results": sorted(results, key=lambda r: r["seed"]),
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key:value for key,value in report.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
