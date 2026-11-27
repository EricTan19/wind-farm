"""Train two matched independent PPO variants with shared or unilateral-hold rewards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

import counterfactual_wake as farm
from reproduce_paper import revision

SEEDS = (0, 1, 2)
TRANSFER_SEED = 0
UPDATES = 128
ENVS = 32
GAMMA = 0.99
LAMBDA = 0.95
MINIBATCH = 240
EPOCHS = 5
LR = 3e-4
CLIP = 0.2
POLICIES = (*farm.ARMS, *farm.BASELINES)


class Agent(nn.Module):
    """An independent Gaussian yaw actor and local critic."""

    def __init__(self):
        super().__init__()
        self.actor = self.network(0.01)
        self.critic = self.network(1.0)
        self.log_std = nn.Parameter(torch.zeros(1))

    @staticmethod
    def network(final_gain):
        layers = [nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)]
        for layer, gain in zip(layers[::2], (np.sqrt(2), np.sqrt(2), final_gain)):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
        return nn.Sequential(*layers)

    def distribution(self, observation):
        return Normal(self.actor(observation).squeeze(-1), self.log_std.exp())


def decision(agents, obs, deterministic=False):
    tensor = torch.from_numpy(obs)
    actions, log_probs, values = [], [], []
    with torch.no_grad():
        for i, agent in enumerate(agents):
            local = tensor[:, i]
            distribution = agent.distribution(local)
            action = distribution.mean if deterministic else distribution.sample()
            actions.append(action)
            if not deterministic:
                log_probs.append(distribution.log_prob(action))
                values.append(agent.critic(local).squeeze(-1))
    moves = torch.stack(actions, axis=1).numpy()
    if deterministic:
        return moves
    return moves, torch.stack(log_probs, axis=1).numpy(), torch.stack(values, axis=1).numpy()


def protocol(output, updates):
    grid_source = Path(farm.__file__)
    source = {str(path.relative_to(farm.ROOT)): farm.digest(path) for path in
              (Path(__file__), grid_source, farm.DATA, farm.CONFIG)}
    prepared = output / "protocol.json"
    settings = {"seeds": list(SEEDS), "transfer_seed": TRANSFER_SEED, "updates": updates,
                "episodes_per_update": ENVS, "decisions_per_episode": farm.MINUTES,
                "joint_training_decisions_per_seed_arm": updates * ENVS * farm.MINUTES,
                "ppo": {"learning_rate": LR, "gamma": GAMMA, "gae_lambda": LAMBDA,
                        "minibatch": MINIBATCH, "epochs": EPOCHS, "clip": CLIP,
                        "hidden_layers": [64, 64]},
                "source_sha256": source}
    if prepared.exists():
        existing = farm.read_json(prepared)
        if any(existing[k] != value for k, value in settings.items()):
            raise ValueError("Frozen training inputs differ. Choose a new output directory.")
        if any(farm.digest(output / name) != checksum for name, checksum in existing["prepared_sha256"].items()):
            raise ValueError("A frozen prepared input changed.")
        return existing

    groups = farm.wind_groups()
    training = groups["train"]
    validation = farm.select_winds(groups["validation"], 4)
    test = farm.select_winds(groups["test"], 1)
    if not training or len(test) != 3:
        raise ValueError("Missing matching training or wind test cases")
    print(f"Preparing FLORIS power and load grid and freezing {len(test)} native wind cases", flush=True)
    lookup_path, grid_path = output / "lookup.json", output / "training_grid.npy"
    solver = farm.FlorisFarm()
    knots = np.stack(np.meshgrid(*farm.AXES, indexing="ij"), axis=-1)
    np.save(grid_path, solver(knots))
    farm.save_json(lookup_path, farm.build_lookup(solver))
    prepared_files = [lookup_path, grid_path]
    for case in test:
        wind_file = output / "native" / case["regime"] / "direction.wnd"
        wind_file.parent.mkdir(parents=True, exist_ok=True)
        farm.write_inflow(wind_file, np.asarray(case["samples"]))
        prepared_files.append(wind_file)
    training_path = output / "training_winds.npy"
    np.save(training_path, np.array([row["samples"] for row in training]))
    prepared_files.append(training_path)
    result = {
        **settings,
        "training_windows": len(training),
        "floris_holdout": validation,
        "native_test": test,
        "wind_selection": "SMARTEOLE before 2018 for training; 2018 for FLORIS holdout, 2019–2020 "
                          "for FAST.Farm test. Bearings shifted by +60 degrees to the row sector. "
                          "Each native case is the middle eligible record in its alignment regime, "
                          "separated from other cases by at least 24 hours. No outcomes used.",
        "reward": "Mean WFCRL normalized power minus local rotor load proxy integrated by time within "
                  "the decision. Both arms use the same farm reward calculation. Difference arm "
                  "subtracts the reward if only that turbine keeps its previous feasible target; "
                  "other applied targets and wind stay fixed. Counterfactual evaluations never advance the plant.",
        "observations": "Each actor sees its own commanded heading and available turn allowance, "
                        "plus shared current upstream speed and direction. Independent actor/critic networks.",
        "constraints": {"decision_interval_s": farm.INTERVAL, "increment_bound_deg": farm.INCREMENT_LIMIT,
                        "heading_bound_deg_from_270": farm.HEADING_LIMIT, "native_warmup_s": farm.WARMUP,
                        "yaw_rate_demand_deg_s": farm.YAW_RATE,
                        "commanded_travel_per_second_deg": farm.TRAVEL_PER_SECOND},
        "prepared_sha256": {str(path.relative_to(output)): farm.digest(path) for path in prepared_files},
        "wfcrl_environment_commit": revision(farm.ROOT / "external/wfcrl-env"),
    }
    farm.save_json(prepared, result)
    return result


def winds_at_controls(samples):
    seconds = np.arange(farm.MINUTES) * farm.INTERVAL
    observed = np.stack([farm.profile(wind, seconds) for wind in samples])
    scoring = np.stack([farm.profile(wind, seconds[:, None] + farm.RAMP_TIMES) for wind in samples])
    return observed, scoring


def rollouts(agents, solver, samples, difference=False, evaluation=False):
    observed, scoring = winds_at_controls(samples)
    heading = np.zeros((len(samples), 3))
    travel = np.zeros_like(heading)
    energy, common_return, mean_load = np.zeros((3, len(samples)))
    collected = []
    for minute in range(farm.MINUTES):
        speed, direction = observed[:, minute].T
        obs = farm.observations(heading, travel, speed, direction, minute)
        if evaluation:
            action = decision(agents, obs, deterministic=True)
        else:
            action, logprob, value = decision(agents, obs)
        target = farm.project(heading, travel, action, minute)
        reward, common, step_energy, load = farm.reward_step(solver, heading, target, scoring[:, minute], difference)
        travel += np.abs(target - heading)
        heading = target
        energy += step_energy
        common_return += common
        mean_load += load / farm.MINUTES
        if not evaluation:
            collected.append((obs, action, logprob, value, reward))
    return collected, {"energy_kwh": energy.tolist(), "common_reward": common_return.tolist(),
                       "commanded_yaw_deg": travel.sum(axis=1).tolist(), "mean_load_proxy": mean_load.tolist()}


def advantages(reward, value):
    result = np.empty_like(reward)
    following, next_value = 0.0, 0.0
    for t in reversed(range(len(reward))):
        following = reward[t] + GAMMA * next_value - value[t] + GAMMA * LAMBDA * following
        result[t] = following
        next_value = value[t]
    return result


def optimize(agents, optimizers, collected, rng):
    obs, action, old_logprob, old_value, reward = (np.stack(field) for field in zip(*collected))
    advantage = advantages(reward, old_value)
    returns = advantage + old_value
    batch = obs.shape[0] * obs.shape[1]
    for i, (agent, optimizer) in enumerate(zip(agents, optimizers)):
        local_obs = torch.from_numpy(obs[:, :, i].reshape(batch, 4))
        actions, logprobs, values, target, adv = [
            torch.as_tensor(x[:, :, i].reshape(batch), dtype=torch.float32)
            for x in (action, old_logprob, old_value, returns, advantage)]
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        for _ in range(EPOCHS):
            for idx in np.array_split(rng.permutation(batch), batch // MINIBATCH):
                ratio = (agent.distribution(local_obs[idx]).log_prob(actions[idx]) - logprobs[idx]).exp()
                loss_policy = torch.maximum(-adv[idx] * ratio, -adv[idx] * ratio.clamp(1 - CLIP, 1 + CLIP)).mean()
                value = agent.critic(local_obs[idx]).squeeze(-1)
                capped = values[idx] + (value - values[idx]).clamp(-CLIP, CLIP)
                loss_value = torch.maximum((value - target[idx]).square(), (capped - target[idx]).square()).mean()
                optimizer.zero_grad()
                (loss_policy + 0.25 * loss_value).backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()


def checkpoint_path(output, arm, seed):
    return output / "training" / arm / f"seed_{seed}" / "agents.pt"


def trained_agents(output, arm, seed):
    path = checkpoint_path(output, arm, seed)
    report = farm.read_json(path.parent / "summary.json")
    if farm.digest(path) != report["checkpoint_sha256"]:
        raise ValueError(f"Changed IPPO checkpoint: {path}")
    agents = [Agent().eval() for _ in range(3)]
    for agent, state in zip(agents, torch.load(path, map_location="cpu", weights_only=True)):
        agent.load_state_dict(state)
    return agents


def train(output, arm, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    wind_rng = np.random.default_rng(seed)
    update_rng = np.random.default_rng(seed + 10000)
    spec = farm.read_json(output / "protocol.json")
    episodes = np.load(output / "training_winds.npy")
    validation = np.array([row["samples"] for row in spec["floris_holdout"]])
    solver = farm.FlorisGrid(output / "training_grid.npy")
    agents = [Agent() for _ in range(3)]
    initial_actors = [{k: v.detach().clone() for k, v in agent.actor.state_dict().items()} for agent in agents]
    optimizers = [torch.optim.Adam(agent.parameters(), lr=LR, eps=1e-5) for agent in agents]
    path = checkpoint_path(output, arm, seed)
    started = time.monotonic()
    training_curve = []
    for update in range(spec["updates"]):
        for optimizer in optimizers:
            optimizer.param_groups[0]["lr"] = LR * (1 - update / spec["updates"])
        data, _ = rollouts(agents, solver, episodes[wind_rng.integers(len(episodes), size=ENVS)],
                           difference=arm == farm.ARMS[1])
        optimize(agents, optimizers, data, update_rng)
        if update == 0 or (update + 1) % 16 == 0 or update + 1 == spec["updates"]:
            _, validation_grid = rollouts(agents, solver, validation, evaluation=True)
            joint_steps = (update + 1) * ENVS * farm.MINUTES
            training_curve.append({
                "updates": update + 1, "joint_training_steps": joint_steps,
                "training_grid_queries": joint_steps * len(farm.RAMP_WEIGHTS) * (4 if arm == farm.ARMS[1] else 1),
                "wall_seconds": time.monotonic() - started,
                **{f"holdout_grid_mean_{key}": float(np.mean(values)) for key, values in validation_grid.items()},
            })
            farm.save_json(path.parent / "learning_curve.json", training_curve)
            print(f"{arm} seed {seed}, update {update + 1} of {spec['updates']}", flush=True)
    _, final_validation = rollouts(agents, farm.FlorisFarm(), validation, evaluation=True)
    change = [max((state[name] - initial[name]).abs().max().item()
                  for name in initial)
              for agent, initial in zip(agents, initial_actors) for state in (agent.actor.state_dict(),)]
    if min(change) <= 0 or not all(np.isfinite(change)):
        raise ValueError("Expected all three independent actors to learn")
    torch.save([agent.state_dict() for agent in agents], path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    farm.save_json(path.parent / "summary.json", {
        "arm": arm, "seed": seed, "status": "completed", "checkpoint_sha256": farm.digest(path),
        "protocol_sha256": farm.digest(output / "protocol.json"),
        "actor_weight_change": change,
        "floris_holdout": [{**case, **{field: values[i] for field, values in final_validation.items()}}
                           for i, case in enumerate(spec["floris_holdout"])],
        "wall_seconds": time.monotonic() - started,
    })


def launch_seed(output, arm, seed):
    path = checkpoint_path(output, arm, seed)
    summary = path.parent / "summary.json"
    if summary.exists():
        saved = farm.read_json(summary)
        if (farm.digest(path) != saved["checkpoint_sha256"]
                or farm.digest(output / "protocol.json") != saved["protocol_sha256"]):
            raise ValueError(f"Checkpoint differs from the frozen protocol: {path}")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "console.log").open("a") as log:
        subprocess.run([sys.executable, __file__, "--output", str(output), "--worker", arm, str(seed)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return farm.read_json(summary)


def training_report(output, spec, jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {(arm, seed): pool.submit(launch_seed, output, arm, seed)
                   for seed in spec["seeds"] for arm in farm.ARMS}
        rows = {key: future.result() for key, future in futures.items()}
    seed_results = []
    for seed in spec["seeds"]:
        arms = {arm: {field: float(np.mean([r[field] for r in rows[arm, seed]["floris_holdout"]]))
                      for field in ("energy_kwh", "commanded_yaw_deg", "mean_load_proxy", "common_reward")}
                for arm in farm.ARMS}
        delta = {field: arms[farm.ARMS[1]][field] - arms[farm.ARMS[0]][field] for field in arms[farm.ARMS[0]]}
        seed_results.append({"seed": seed, **arms, "difference_minus_shared": delta})
    farm.save_json(output / "floris_comparison.json", {
        "status": "completed", "holdout_episodes": len(spec["floris_holdout"]),
        "seed_results": seed_results, "transfer_seed_selected_before_training": spec["transfer_seed"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=farm.OUT)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--worker", nargs=2, metavar=("ARM", "SEED"))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.updates < 1:
        parser.error("Jobs and updates must be positive")
    os.environ.setdefault("MPLCONFIGDIR", str(farm.ROOT / ".cache/matplotlib"))
    output = args.output.resolve()
    if args.worker:
        arm, seed = args.worker
        train(output, arm, int(seed))
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = protocol(output, args.updates)
        if not args.prepare:
            training_report(output, spec, args.jobs)


if __name__ == "__main__":
    main()
