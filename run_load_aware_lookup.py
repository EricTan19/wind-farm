"""Evaluate a load-aware FLORIS table on the archived matched FAST.Farm winds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from pathlib import Path

import numpy as np

import counterfactual_wake as farm
import run_counterfactual_fastfarm as native
from run_counterfactual_fastfarm_multiseed import contrast, copy_frozen, means
from run_counterfactual_fastfarm_replay import freeze


POLICY = "load_aware_lookup"
POWER_LOOKUP = "floris_lookup"
REFERENCES = (POWER_LOOKUP, *farm.ARMS)
OUT = farm.OUT / POLICY


def build_table(power_table):
    solver = farm.FlorisFarm()

    def reward_at_heading(points):
        power, load = np.moveaxis(solver(points), -1, 0)
        # A constant wind and settled heading make the IPPO ramp average
        # equal to this per-sample reward, with the original load weight 1.
        return np.stack((1000 * power / (3 * points[..., 0] ** 3) - load, load), axis=-1)

    selected = farm.build_lookup(reward_at_heading)
    for axis in ("speeds", "directions"):
        np.testing.assert_array_equal(selected[axis], power_table[axis])
    nodes = np.stack(np.meshgrid(selected["speeds"], selected["directions"], indexing="ij"), axis=-1)
    table = {key: selected[key] for key in ("speeds", "directions", "yaw_offsets")}
    original_points = np.concatenate((nodes, power_table["yaw_offsets"]), axis=-1)
    selected_points = np.concatenate((nodes, table["yaw_offsets"]), axis=-1)
    original_power, original_load = np.moveaxis(solver(original_points), -1, 0)
    selected_power, selected_load = np.moveaxis(solver(selected_points), -1, 0)
    factor = 1000 / (3 * nodes[..., 0] ** 3)
    original_score = original_power * factor - original_load
    selected_score = selected_power * factor - selected_load
    np.testing.assert_allclose(original_power, power_table["optimized_power_mw"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(selected_score, selected["optimized_power_mw"], rtol=0, atol=1e-9)
    if np.any(selected_score < original_score - 1e-9):
        raise ValueError("The load-aware selection scored below a feasible archived candidate")
    if np.any(selected_power > original_power + 1e-9):
        raise ValueError("The archived power table did not maximize power over the same candidate set")
    changed = np.any(selected_points[..., 2:] != original_points[..., 2:], axis=-1)
    table.update({"selected_power_mw": selected_power.tolist(), "selected_load_proxy": selected_load.tolist(),
                  "selected_normalized_reward": selected_score.tolist()})
    audit = {"grid_entries": int(changed.size), "yaw_settings_changed": int(changed.sum()),
             "mean_power_change_mw": float((selected_power - original_power).mean()),
             "mean_load_proxy_change": float((selected_load - original_load).mean()),
             "mean_normalized_reward_change": float((selected_score - original_score).mean())}
    return table, audit


def prepare(output):
    training_file = farm.OUT / "protocol.json"
    reference_file = farm.OUT / "native/protocol.json"
    report_file = farm.OUT / "native_multiseed/comparison.json"
    training, reference, report = map(farm.read_json, (training_file, reference_file, report_file))
    if (reference["training_protocol_sha256"] != farm.digest(training_file)
            or reference["episodes"] != training["native_test"] or report["status"] != "completed"
            or report["ppo_training_seeds"] != training["seeds"]):
        raise ValueError("Archived FAST.Farm reports disagree with the training protocol")
    for name, sha in {**reference["source_sha256"], **training["source_sha256"]}.items():
        if farm.digest(farm.ROOT / name) != sha:
            raise ValueError(f"Archived source or simulator changed: {name}")
    power_file = farm.OUT / "lookup.json"
    power_sha = training["prepared_sha256"]["lookup.json"]
    if farm.digest(power_file) != power_sha:
        raise ValueError("Archived power lookup changed")

    wind_hashes = {}
    for case in reference["episodes"]:
        relative = Path("native") / case["regime"] / "direction.wnd"
        sha = training["prepared_sha256"][str(relative)]
        copy_frozen(farm.OUT / relative, output / relative, sha)
        wind_hashes[str(relative)] = sha
    table, audit = build_table(farm.read_json(power_file))
    freeze(output / "lookup.json", table)
    protocol = {"policy": POLICY, "objective": "1000 * power_mw / (3 * wind_speed_m_s**3) - floris_load_proxy",
                "load_weight": 1, "lookup_sha256": farm.digest(output / "lookup.json"),
                "power_lookup_sha256": power_sha, "runner_sha256": farm.digest(Path(__file__)),
                "archived_native_protocol_sha256": farm.digest(reference_file),
                "archived_comparison_sha256": farm.digest(report_file), "table_audit": audit,
                "episodes": reference["episodes"], "warmup_s": reference["warmup_s"],
                "scored_duration_s": reference["scored_duration_s"],
                "threads_per_worker": reference["threads_per_worker"]}
    freeze(output / "protocol.json", {"transfer_seed": reference["seed"], "prepared_sha256": wind_hashes})
    freeze(output / "native/protocol.json", protocol)
    print(f"Load-aware lookup changed {audit['yaw_settings_changed']}/{audit['grid_entries']} wind-grid entries.",
          flush=True)
    return protocol, report


def run_verified(output, protocol, case):
    regime = case["regime"]
    protocol_sha = farm.digest(output / "native/protocol.json")
    if farm.digest(output / "lookup.json") != protocol["lookup_sha256"]:
        raise ValueError("Prepared load-aware lookup changed")
    result = native.run_case(output, regime, POLICY, protocol["threads_per_worker"], protocol_sha)
    folder = output / "native" / regime / POLICY
    archived = farm.OUT / "native" / regime / POWER_LOOKUP
    provenance = farm.read_json(folder / "provenance.json")
    reference = farm.read_json(archived / "provenance.json")
    if (result["status"] != "completed" or result["policy"] != POLICY or result["regime"] != regime
            or result["seed"] is not None or result["command_envelope_violations"] != 0
            or result["warmup_s"] != protocol["warmup_s"] or result["duration_s"] != protocol["scored_duration_s"]
            or provenance["inputs_sha256"] != reference["inputs_sha256"]
            or provenance["native_wind_sha256"] != reference["native_wind_sha256"]):
        raise ValueError(f"Load-aware run does not match the archived plant inputs: {regime}")
    frames = round(protocol["warmup_s"] / native.native.DT)
    columns = [f"turbine_{i+1}_power_mw" for i in range(3)]
    traces = [[[row[c] for c in columns] for row in native.load_trace(path, "trajectory.csv")[:frames]]
              for path in (folder, archived)]
    np.testing.assert_allclose(*traces, rtol=0, atol=1e-6)
    decisions = native.load_trace(folder, "decisions.csv")[::10]
    np.testing.assert_array_equal([r["minute"] for r in decisions], [0, 10, 20])
    np.testing.assert_allclose([[r["observed_speed_m_s"], r["observed_direction_deg"]] for r in decisions],
                               case["samples"], rtol=0, atol=0.025)
    return result


def report(output, protocol, archived, added):
    references = {policy: [r for r in archived["runs"] if r["policy"] == policy] for policy in REFERENCES}
    by_policy = {**references, POLICY: list(added.values())}
    paired = {policy: [(added[r["regime"]], r) for r in runs] for policy, runs in references.items()}
    farm.save_json(output / "comparison.json", {
        "status": "completed", "protocol": protocol, "new_rollouts": len(added),
        "distinct_winds": len(added), "archived_rollouts": sum(map(len, references.values())),
        "ippo_training_seeds": archived["ppo_training_seeds"],
        "per_episode_means": {policy: means(runs) for policy, runs in by_policy.items()},
        "by_wind": {wind: {policy: means([r for r in runs if r["regime"] == wind])
                           for policy, runs in by_policy.items()} for wind in added},
        "load_aware_vs": {policy: contrast(pairs) for policy, pairs in paired.items()},
        "runs": [r for results in by_policy.values() for r in results],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, archived = prepare(output)
        if args.prepare:
            return
        completed, errors = {}, {}
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_verified, output, protocol, case): case["regime"]
                       for case in protocol["episodes"]}
            for future in as_completed(futures):
                wind = futures[future]
                try:
                    completed[wind] = future.result()
                    print(f"Verified {wind}: {completed[wind]['energy_kwh']:.2f} kWh", flush=True)
                except Exception as error:
                    errors[wind] = str(error)
                    print(f"Failed {wind}: {error}", flush=True)
        if errors:
            raise RuntimeError(f"Unresolved FAST.Farm runs: {errors}")
        report(output, protocol, archived, completed)


if __name__ == "__main__":
    main()
