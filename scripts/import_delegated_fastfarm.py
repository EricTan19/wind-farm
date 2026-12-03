"""Accept completed cases from the Windows overnight kit into the local batch."""

import argparse
from pathlib import Path, PureWindowsPath

import counterfactual_wake as farm
import run_wfcrl_reward_fastfarm as native
import run_wfcrl_reward_fastfarm_45min as runner


def without(value, key):
    return {name: field for name, field in value.items() if name != key}


def checkpoint_hashes(signature):
    return sorted((PureWindowsPath(path).name, digest)
                  for path, digest in signature["checkpoint_sha256"].items())


def import_results(output, sources):
    protocol_path = output / "protocol.json"
    protocol = without(farm.read_json(protocol_path), "training_directory")
    native_protocol_path = output / "fastfarm_protocol.json"
    native_protocol = without(farm.read_json(native_protocol_path), "training_protocol_sha256")
    reserved = {tuple(case) for case in farm.read_json(output / "delegated_cases.json")}
    results = {}
    for source in sources:
        remote_protocol = source / "protocol.json"
        remote_native = source / "fastfarm_protocol.json"
        signature = farm.read_json(remote_native)
        if (without(farm.read_json(remote_protocol), "training_directory") != protocol
                or without(signature, "training_protocol_sha256") != native_protocol
                or signature["training_protocol_sha256"] != farm.digest(remote_protocol)):
            raise ValueError(f"Evaluation protocol differs in {source}")
        remote_native_sha = farm.digest(remote_native)
        for row in farm.read_json(source / "fastfarm_comparison.json")["runs"]:
            case = (row["training"], row["wind"], row["arm"], row["seed"])
            previous = row["inputs"]
            expected = native.inputs_signature(output, case)
            if (case not in reserved or case in results or row["status"] != "completed"
                    or previous["case"] != expected["case"] or previous["inflow"] != expected["inflow"]
                    or previous["native_protocol_sha256"] != remote_native_sha
                    or checkpoint_hashes(previous) != checkpoint_hashes(expected)):
                raise ValueError(f"Invalid or duplicate delegated case {case} in {source}")
            results[case] = {**row, "inputs": expected, "delegated_inputs": previous}

    for case, row in results.items():
        path = native.task_folder(output / ".delegated-results", case) / "summary.json"
        if path.exists() and farm.read_json(path) != row:
            raise ValueError(f"A different result is already in the inbox: {path}")
    for case, row in results.items():
        path = native.task_folder(output / ".delegated-results", case) / "summary.json"
        if not path.exists():
            farm.save_json(path, row)
    return len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=runner.evaluation.training.ABLAINCOURT_OUTPUT.with_name(
        "wfcrl_reward_experiment_45min_fastfarm"))
    args = parser.parse_args()
    output = args.output.resolve()
    with native.native.exclusive_lock(output / ".delegated-import.lock"):
        count = import_results(output, [path.resolve() for path in args.sources])
    print(f"Verified and staged {count} delegated rollouts for the local coordinator.")


if __name__ == "__main__":
    main()
