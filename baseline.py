"""Run WFCRL's zero-yaw policy on constant-inflow FLORIS and save physical metrics."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def energy_mwh(power_mw, dt_seconds):
    """Integrate interval-average power; rows are intervals and columns turbines."""
    power = np.asarray(power_mw, dtype=float)
    if power.ndim != 2 or power.shape[0] == 0:
        raise ValueError("Power must be a nonempty time-by-turbine matrix")
    if not np.isfinite(power).all() or not np.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("Power must be finite and the interval must be positive")
    return float(power.sum() * dt_seconds / 3600.0)


def run_baseline(layout="Ablaincourt", steps=150, wind_speed=8.0,
                 wind_direction=270.0, seed=0, output=None, plot=True):
    if steps <= 0 or not np.isfinite(wind_speed) or not 3 <= wind_speed <= 28:
        raise ValueError("Use positive steps and a wind speed from 3 to 28 m/s")
    if not np.isfinite(wind_direction) or not 0 <= wind_direction < 360:
        raise ValueError("Wind direction must be in [0, 360) degrees")

    # Both FLORIS and upstream imports can initialize matplotlib's font cache.
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    from wfcrl import environments as envs

    output = Path(output or ROOT / "results" / f"{layout.lower()}_zero_yaw").resolve()
    output.mkdir(parents=True, exist_ok=True)
    environment_id = f"{layout}_Floris"
    np.random.seed(seed)
    original_cwd = Path.cwd()
    start = time.perf_counter()
    env = None
    try:
        # Keep the generated upstream YAML next to the result it describes.
        os.chdir(output)
        # Upstream reset advances FLORIS once. Reserve that initialization step
        # separately so the recorded rollout contains exactly `steps` intervals.
        env = envs.make(environment_id, max_num_steps=steps + 1, log=False, load_coef=1.0)
        obs = env.reset(seed=seed, options={
            "wind_speed": wind_speed, "wind_direction": wind_direction,
        })
        np.testing.assert_allclose(obs["freewind_measurements"],
                                   [wind_speed, wind_direction], rtol=1e-6)
        initial_yaw = np.asarray(obs["yaw"]).copy()
        powers, yaws, rewards, load_proxies = [], [], [], []
        for step in range(steps):
            obs, reward, terminated, truncated, info = env.step({
                "yaw": np.zeros(env.num_turbines, dtype=np.float32),
            })
            # WFCRL converts native FLORIS W to MW in WindFarmMDP.step_interface.
            powers.append(np.asarray(info["power"], dtype=float).copy())
            yaws.append(np.asarray(obs["yaw"], dtype=float).copy())
            rewards.append(float(np.asarray(reward).item()))
            load_proxies.append(float(np.mean(np.abs(info["load"]))))
            if terminated or truncated:
                if step + 1 != steps:
                    raise RuntimeError(f"Episode ended early at step {step + 1}")
                break
        if not (terminated or truncated):
            raise RuntimeError("Episode did not finish at the requested horizon")

        powers, yaws = np.stack(powers), np.stack(yaws)
        dt = float(env.dt)
        # Check the wrapper conversion against the native FLORIS power output.
        native_power_w = env.mdp.interface.fi.get_turbine_powers().reshape(-1)
        np.testing.assert_allclose(powers[-1], native_power_w / 1e6, rtol=1e-12)
        np.testing.assert_allclose(yaws, 0.0, atol=0.0)
        np.testing.assert_allclose(powers, np.broadcast_to(powers[0], powers.shape),
                                   rtol=1e-12, atol=1e-12)
        if not np.isfinite(powers).all() or np.any(powers < 0):
            raise RuntimeError("Nonfinite or negative power encountered")
        if not np.any(powers > 0):
            raise RuntimeError("All turbines produced zero power")

        # Save exact generated configuration and identify it by content hash.
        generated = sorted(output.glob("__simul__/floris/*/case.yaml"),
                           key=lambda path: path.stat().st_mtime_ns)
        if not generated:
            raise RuntimeError("Generated FLORIS configuration was not found")
        config_bytes = generated[-1].read_bytes()
        (output / "floris.yaml").write_bytes(config_bytes)
        positions = np.column_stack([env.farm_case.xcoords, env.farm_case.ycoords])
        yaw_travel = float(np.abs(np.diff(np.vstack([initial_yaw, yaws]), axis=0)).sum())
        summary = {
            "policy": "zero_yaw_increment_from_zero_initial_yaw",
            "environment": environment_id,
            "simulator": "FLORIS 3.5 (steady state; no wake or actuator dynamics)",
            "seed": seed,
            "wind_speed_m_s": wind_speed,
            "wind_direction_deg": wind_direction,
            "num_turbines": int(env.num_turbines),
            "steps": len(powers),
            "interval_seconds": dt,
            "represented_duration_hours": len(powers) * dt / 3600.0,
            "mean_farm_power_mw": float(powers.sum(axis=1).mean()),
            "energy_mwh": energy_mwh(powers, dt),
            "mean_turbine_power_mw": powers.mean(axis=0).tolist(),
            "yaw_travel_deg_total": yaw_travel,
            "max_abs_yaw_deg": float(np.abs(yaws).max()),
            "wfcrl_reward_sum_load_coef_1": float(sum(rewards)),
            "load_indicator": "FLORIS upstream proxy, not physical fatigue damage",
            "wall_seconds": time.perf_counter() - start,
            "python_version": platform.python_version(),
            "wfcrl_commit": subprocess.check_output(
                ["git", "-C", str(ROOT / "external/wfcrl-env"), "rev-parse", "HEAD"],
                text=True).strip(),
            "package_versions": {name: importlib.metadata.version(name) for name in
                                 ["WFCRL", "FLORIS", "numpy", "scipy", "mpi4py"]},
            "floris_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "checks": {"zero_yaw": True, "constant_inflow_constant_power": True,
                       "native_w_to_mw": True, "completed_horizon": True},
            "interpretation": "Installation baseline, not a reproduction of a trained policy or a dynamic evaluation.",
        }
    finally:
        if env is not None:
            env.close()
        os.chdir(original_cwd)

    fields = ["step", "time_end_s", "farm_power_mw", "cumulative_energy_mwh",
              "wfcrl_reward", "load_proxy_mean_abs"]
    fields += [f"turbine_{i + 1}_power_mw" for i in range(powers.shape[1])]
    fields += [f"turbine_{i + 1}_yaw_deg" for i in range(yaws.shape[1])]
    cumulative = np.cumsum(powers.sum(axis=1)) * dt / 3600.0
    with (output / "trajectory.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for t in range(len(powers)):
            writer.writerow([t, (t + 1) * dt, powers[t].sum(), cumulative[t],
                             rewards[t], load_proxies[t], *powers[t], *yaws[t]])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if plot:
        save_plot(output, positions, powers.mean(axis=0), summary)
    print(json.dumps(summary, indent=2))
    print(f"Results saved to {output}")
    return summary


def save_plot(output, positions, mean_powers, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].scatter(positions[:, 0], positions[:, 1], s=90, c=mean_powers,
                    cmap="viridis", vmin=0, vmax=max(mean_powers))
    for i, (x, y) in enumerate(positions):
        axes[0].annotate(str(i + 1), (x, y), xytext=(0, 10),
                         textcoords="offset points", ha="center")
    axes[0].set(xlabel="Farm x (m)", ylabel="Farm y (m)", title="Turbine layout")
    axes[0].margins(0.15)
    axes[1].bar(np.arange(1, len(mean_powers) + 1), mean_powers, color="#197b84")
    axes[1].set(xlabel="Turbine", ylabel="Power (MW)", title="Zero yaw: steady-state power")
    fig.suptitle(f"{summary['environment']} | {summary['wind_speed_m_s']:g} m/s, "
                 f"{summary['wind_direction_deg']:g}° | "
                 f"Farm: {summary['mean_farm_power_mw']:.3f} MW")
    fig.savefig(output / "baseline.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["Ablaincourt", "Turb3_Row1", "Turb1_Row1"],
                        default="Ablaincourt")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--wind-speed", type=float, default=8.0)
    parser.add_argument("--wind-direction", type=float, default=270.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    run_baseline(args.layout, args.steps, args.wind_speed, args.wind_direction,
                 args.seed, args.output, plot=not args.no_plot)
