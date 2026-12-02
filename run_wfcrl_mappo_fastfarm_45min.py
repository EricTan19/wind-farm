"""Evaluate both frozen MAPPO variants in the matched 45-minute FAST.Farm protocol."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import counterfactual_wake as farm
import run_wfcrl_reward_fastfarm as evaluation
import run_wfcrl_reward_fastfarm_45min as ippo_native
import train_wfcrl_mappo_experiment as training
from run_counterfactual_fastfarm_multiseed import copy_frozen


RUNNER = Path(__file__).resolve()
ARCHIVE = ippo_native.OUTPUT
SCOPES = ("constant", "transfer", "changing")
METRICS = ("energy_kwh", "yaw_travel_deg")


def matched_protocol(output):
    protocol = farm.read_json(output / "protocol.json")
    if (protocol.get("algorithm") != "MAPPO"
            or protocol["workflow_sha256"] != farm.digest(training.RUNNER)
            or protocol["matched_ippo_protocol_sha256"] != farm.digest(ARCHIVE / "protocol.json")):
        raise ValueError("Use the MAPPO output from the matched training workflow")
    return protocol


def archived_baselines(output, protocol):
    source = ARCHIVE / "fastfarm_comparison.json"
    report = farm.read_json(source)
    archived_path = ARCHIVE / "fastfarm_protocol.json"
    archived = farm.read_json(archived_path)
    if (report["status"] != "completed" or report["completed_rollouts"] != 64
            or archived["training_protocol_sha256"] != protocol["matched_ippo_protocol_sha256"]
            or archived["workflow_sha256"] != farm.digest(ippo_native.RUNNER)
            or protocol["evaluation_45min"]["original_evaluation_runner_sha256"]
            != farm.digest(ippo_native.ORIGINAL_RUNNER)):
        raise ValueError("The completed IPPO report does not match the archived simulator workflow")

    copy_frozen(ippo_native.REFERENCE / "native_lookup.json", output / "native_lookup.json",
                archived["lookup_sha256"])
    evaluation.plant_protocol(output, archived["threads_per_worker"])
    current = farm.read_json(output / "fastfarm_protocol.json")
    for key in archived.keys() - {"training_protocol_sha256", "workflow_sha256"}:
        if current[key] != archived[key]:
            raise ValueError(f"FAST.Farm setting differs from the IPPO comparison: {key}")

    entries = {}
    for row in report["runs"]:
        if row["arm"] not in farm.BASELINES:
            continue
        item = (row["training"], row["wind"], row["arm"], row["seed"])
        signature = evaluation.inputs_signature(output, item)
        expected = archived["changing"]
        if (row["status"] != "completed" or item in entries or row["seed"] != -1
                or any(row[key] != expected[key] for key in ("warmup_s", "duration_s", "decision_interval_s"))
                or row["inputs"] != {**signature, "native_protocol_sha256": farm.digest(archived_path)}):
            raise ValueError(f"Archived conventional baseline is incompatible: {item}")
        entries[item] = {**row, "reused_from": str(source.relative_to(farm.ROOT))}
    if len(entries) != 6:
        raise ValueError("Expected two archived conventional controllers on each of the three changing winds")
    return archived["threads_per_worker"], report, entries


def compare_architectures(output, mappo, ippo):
    def effects(report):
        return {(row["training"], row["inflow"], row["wind"], row["seed"]): row
                for row in report["paired_differences"] if row["comparison"] == "shared_reward"}

    independent, centralized = effects(ippo), effects(mappo)
    if independent.keys() != centralized.keys() or len(centralized) != 29:
        raise ValueError("Expected 29 matched seed/wind pairs in both architecture reports")
    rows = []
    for key in sorted(centralized):
        scenario, inflow, wind, seed = key
        a = {metric: independent[key][metric] for metric in METRICS}
        b = {metric: centralized[key][metric] for metric in METRICS}
        rows.append({"training": scenario, "inflow": inflow, "wind": wind, "seed": seed,
                     "ippo_difference_minus_shared": a, "mappo_difference_minus_shared": b,
                     "mappo_minus_ippo_reward_effect": {metric: b[metric] - a[metric] for metric in METRICS}})
    summaries = []
    for scenario, inflow in sorted({(r["training"], r["inflow"]) for r in rows}):
        selected = [r for r in rows if (r["training"], r["inflow"]) == (scenario, inflow)]
        columns = ("ippo_difference_minus_shared", "mappo_difference_minus_shared", "mappo_minus_ippo_reward_effect")
        summaries.append({"training": scenario, "inflow": inflow, "paired_cases": len(selected),
                          **{column: {metric: mean(r[column][metric] for r in selected) for metric in METRICS}
                             for column in columns}})
    farm.save_json(output / "architecture_comparison.json", {
        "status": "completed", "ippo_report_sha256": farm.digest(ARCHIVE / "fastfarm_comparison.json"),
        "mappo_report_sha256": farm.digest(output / "fastfarm_comparison.json"),
        "cohorts": summaries, "paired_reward_effects": rows,
    })


def run(output, args, protocol):
    with patch.object(farm, "MINUTES", ippo_native.MINUTES), \
            patch.object(evaluation, "PAPER_SCORE_STEPS", ippo_native.REFERENCE_STEPS), \
            patch.object(evaluation, "__file__", str(RUNNER)), \
            patch.object(evaluation.training, "checkpoint_files", training.checkpoint_files), \
            patch.object(evaluation.training, "load_policy", training.load_policy):
        if args.worker:
            scenario, wind, arm, seed = args.worker
            signature = farm.read_json(output / "fastfarm_protocol.json")
            if (signature["workflow_sha256"] != farm.digest(RUNNER)
                    or signature["training_protocol_sha256"] != farm.digest(output / "protocol.json")):
                raise ValueError("The MAPPO FAST.Farm workflow changed after preparation")
            evaluation.worker(output, (scenario, wind, arm, int(seed)), signature["threads_per_worker"])
            return
        threads, ippo, baselines = archived_baselines(output, protocol)
        tasks = evaluation.make_tasks(protocol, SCOPES)
        if not set(baselines).issubset(tasks) or len(tasks) != 64:
            raise ValueError("Expected 58 learned runs and six archived baselines")
        if args.prepare_only:
            print(f"Prepared 58 MAPPO rollouts and verified {len(baselines)} archived baselines in {output}", flush=True)
            return

        for item in training.tasks():
            try:
                training.checkpoint_files(output, *item)
            except FileNotFoundError as error:
                raise SystemExit(f"Complete MAPPO training before starting FAST.Farm. Missing {error.filename}")

        launch_worker = evaluation.launch

        def launch_with_baselines(output, item, threads):
            if item in baselines:
                return baselines[item]
            return launch_worker(output, item, threads)

        with patch.object(evaluation, "launch", launch_with_baselines):
            evaluation.run_all(output, tasks, args.jobs, threads, "", wait_for_training=False)
        path = output / "fastfarm_comparison.json"
        report = farm.read_json(path)
        report.update(algorithm="MAPPO", new_rollouts=58, reused_baseline_rollouts=len(baselines))
        farm.save_json(path, report)
        compare_architectures(output, report, ippo)
        print(f"MAPPO and IPPO comparisons wrote to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=training.OUTPUT)
    parser.add_argument("--jobs", type=int, default=4)
    # The archived scheduler passes --threads to each worker. The frozen native
    # protocol is authoritative for the thread count.
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--worker", nargs=4, metavar=("TRAINING", "WIND", "REWARD", "SEED"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("Use at least one FAST.Farm job")
    output = args.output.resolve()
    if not (output / "protocol.json").exists():
        parser.error("Prepare or train MAPPO with train_wfcrl_mappo_experiment.py first")
    protocol = matched_protocol(output)
    if args.worker:
        run(output, args, protocol)
        return
    with (output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(output, args, protocol)


if __name__ == "__main__":
    main()
