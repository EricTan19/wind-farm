"""Evaluate Ablaincourt controllers on the website's 45-minute inflows in FLORIS."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

import counterfactual_wake as farm
import run_wfcrl_reward_fastfarm as matched
import train_wfcrl_reward_experiment as training

MINUTES = 45
REFERENCE = farm.ROOT / "results/wfcrl_reward_experiment_45min/protocol.json"


def lookup_table(interface):
    from floris.tools.optimization.yaw_optimization.yaw_optimizer_sr import YawOptimizationSR

    speeds = np.arange(5.0, 13.1, 0.5)
    directions = np.arange(255.0, 285.1)
    model = interface.copy()
    model.reinitialize(wind_speeds=speeds, wind_directions=directions)
    optimizer = YawOptimizationSR(model, minimum_yaw_angle=-40, maximum_yaw_angle=40,
                                 exploit_layout_symmetry=False)
    table = optimizer.optimize().sort_values(["wind_direction", "wind_speed"])
    np.testing.assert_allclose(table["wind_direction"], np.repeat(directions, len(speeds)))
    np.testing.assert_allclose(table["wind_speed"], np.tile(speeds, len(directions)))
    offsets = np.stack(table["yaw_angles_opt"]).reshape(len(directions), len(speeds), -1)
    return {"speeds": speeds.tolist(), "directions": directions.tolist(),
            "yaw_offsets": offsets.tolist(), "optimizer": "FLORIS Serial Refine"}


def run_episode(env, case, agents, action, destination):
    row, = training.evaluation_episodes(env, agents, action, [case], history=True)
    power = np.column_stack([env.history[a]["power"] for a in env.possible_agents])
    yaw = np.column_stack([[obs["yaw"] for obs in env.history[a]["observation"]]
                           for a in env.possible_agents])[1:]
    # WFCRL advances the simulator during reset with wind at index zero.
    winds = training.wind_profile(case, MINUTES + 1)[1:] if case else np.broadcast_to(
        training.CONSTANT_WIND, (MINUTES, 2))
    times = np.arange(1, MINUTES + 1) * farm.INTERVAL
    energy = power.sum(axis=1).cumsum() * farm.INTERVAL / 3.6
    np.testing.assert_allclose(energy[-1], row["energy_kwh"])
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "trajectory.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_end_s", "wind_speed_m_s", "wind_direction_deg",
                         "cumulative_energy_kwh",
                         *[f"turbine_{i+1}_power_mw" for i in range(env.num_turbines)],
                         *[f"turbine_{i+1}_yaw_deg" for i in range(env.num_turbines)]])
        writer.writerows(np.column_stack((times, winds, energy, power, yaw)))
    return row


def evaluate(checkpoints, output):
    training.configure_python()
    from mpi4py import rc
    rc.initialize = False
    from wfcrl import environments

    spec = farm.read_json(checkpoints / "protocol.json")
    if spec.get("layout") != training.ABLAINCOURT_ENV:
        raise ValueError("Expected Ablaincourt training checkpoints")
    reference = farm.read_json(REFERENCE)
    cases = {case["regime"]: case for case in reference["test"]}
    for case in spec["test"]:
        extended = cases[case["regime"]]
        if extended["start"] != case["start"] or extended["samples"][:len(case["samples"])] != case["samples"]:
            raise ValueError(f"Held-out wind differs from the website protocol: {case['regime']}")
    tasks = matched.make_tasks(spec, ("constant", "transfer", "changing"))
    # Verify all policies exist before generating an evaluation report.
    policies = {(scenario, arm, seed): training.checkpoint_files(checkpoints, scenario, arm, seed)
                for scenario, arm, seed in dict.fromkeys(
                    (scenario, arm, seed) for scenario, _, arm, seed in tasks if arm in farm.ARMS)}
    protocol = {
        "layout": training.ABLAINCOURT_ENV, "simulator": "FLORIS 3.5",
        "requested_steps_per_training_run": spec["requested_steps_per_run"],
        "training_protocol_sha256": farm.digest(checkpoints / "protocol.json"),
        "website_inflow_protocol_sha256": farm.digest(REFERENCE),
        "duration_s": MINUTES * farm.INTERVAL, "decision_interval_s": farm.INTERVAL,
        "yaw_metric": "Total WFCRL yaw-target travel in degrees",
        "constant_wind": list(training.CONSTANT_WIND), "test": list(cases.values()),
        "evaluation_workflow_sha256": farm.digest(Path(__file__).resolve()),
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and farm.read_json(protocol_path) != protocol:
        raise ValueError(f"Output already contains a different evaluation protocol: {output}")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    env = environments.make(training.ABLAINCOURT_ENV, max_num_steps=MINUTES + 1,
                            load_coef=1.0, log=True)
    try:
        positions = np.column_stack((env.farm_case.xcoords, env.farm_case.ycoords)).tolist()
        interface = env.mdp.interface
        # A wind generator bound at reset must be replaced for each episode,
        # including when entering a fixed-wind episode.
        default_wind_generator = interface._make_wind_generator
        training.bind_winds(env)
        lookup = lookup_table(interface.fi)
        speeds, directions, offsets = map(np.asarray,
                                          (lookup["speeds"], lookup["directions"], lookup["yaw_offsets"]))
        farm.save_json(output / "lookup.json", lookup)
        farm.save_json(protocol_path, protocol)
        agents_by_policy = {key: training.load_policy(env, paths) for key, paths in policies.items()}
        results = []
        for item in tasks:
            scenario, wind, arm, seed = item
            case = cases.get(wind)
            interface._make_wind_generator = default_wind_generator
            if arm in farm.ARMS:
                agents, action = agents_by_policy[scenario, arm, seed]
            else:
                def action(agent, observation, last_action=None):
                    target = 0.0
                    if arm == "floris_lookup":
                        speed, direction = interface.avg_wind()
                        i = np.abs(directions - direction).argmin()
                        j = np.abs(speeds - speed).argmin()
                        target = offsets[i, j, agent]
                    return {"yaw": np.asarray([np.clip(target - observation["yaw"], -5, 5)],
                                              dtype=np.float32)}

                agents = list(range(env.num_turbines))
            destination = output / "floris" / scenario / wind / arm / (
                f"seed_{seed}" if seed >= 0 else "table")
            result = run_episode(env, case, agents, action, destination)
            row = {**result, "training": scenario, "arm": arm, "wind": wind, "seed": seed,
                   "inflow": "changing" if case else "constant"}
            farm.save_json(destination / "summary.json", row)
            results.append(row)
    finally:
        env.close()

    farm.save_json(output / "floris_comparison.json", {
        "status": "completed", "layout": protocol["layout"], "simulator": protocol["simulator"],
        "completed_rollouts": len(results), "planned_rollouts": len(tasks),
        "comparisons": training.summarize(results), "paired_differences": matched.paired_differences(results),
        "runs": results,
    })
    website = {
        "layout": protocol["layout"], "simulator": protocol["simulator"],
        "turbinePositionsMetres": positions,
        "decisionIntervalSeconds": protocol["decision_interval_s"], "yawMetric": protocol["yaw_metric"],
        "trainingSteps": spec["requested_steps_per_run"],
        "winds": {regime: case["samples"] for regime, case in cases.items()},
        "runs": [{"test": "main" if row["training"] == "changing" else
                           "transfer" if row["inflow"] == "changing" else "constant",
                  "wind": row["wind"], "controller": row["arm"], "seed": row["seed"],
                  "energy": row["energy_kwh"], "yaw": row["yaw_travel_deg"]} for row in results],
    }
    (output / "data.js").write_text("window.ablaincourtFlorisData = "
                                    + json.dumps(website, allow_nan=False) + ";\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=training.ABLAINCOURT_OUTPUT)
    parser.add_argument("--output", type=Path,
                        default=training.ABLAINCOURT_OUTPUT.with_name("wfcrl_reward_experiment_45min_floris"))
    args = parser.parse_args()
    evaluate(args.checkpoints.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
