"""Compare the completed five-seed experiment with Table 7 and a matched greedy policy."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np


def greedy_reference(output):
    from wfcrl import environments as envs
    from utils import eval_policies
    env = envs.make("Dec_Turb3_Row1_Floris", max_num_steps=150, load_coef=1)
    try:
        score = eval_policies(env, [None]*3,
                              lambda agent, obs, last_action: {"yaw": np.zeros(1, np.float32)})
        powers = np.column_stack([env.history[a]["power"] for a in env.possible_agents])
        loads = np.stack([env.history[a]["load"] for a in env.possible_agents], axis=1)
        np.testing.assert_allclose(score,
            (powers.mean(1)*1000/8**3 - np.abs(loads).mean((1,2))).sum(), atol=1e-5)
        result = {"score": float(score), "mean_farm_power_mw": float(powers.sum(1).mean()),
                  "energy_mwh": float(powers.sum()*60/3600), "physical_control_intervals": len(powers)}
        (output / "greedy_reference.json").write_text(json.dumps(result, indent=2)+"\n")
        return result
    finally:
        env.close()


def verify_saved_checkpoint(result, output):
    import torch
    from baseline_ippo import Agent
    from extractors import VectorExtractor
    from utils import eval_policies
    from wfcrl import environments as envs
    env = envs.make("Dec_Turb3_Row1_Floris", max_num_steps=150, load_coef=1)
    try:
        obs_extractor = VectorExtractor(env.observation_space(env.possible_agents[0]))
        action_extractor = VectorExtractor(env.action_space(env.possible_agents[0]))
        agents=[]
        run_directory=next((output/f"seed_{result['seed']}/runs").iterdir())
        for i in range(3):
            agent=Agent(obs_extractor.space,action_extractor.space,(64,64))
            agent.load_state_dict(torch.load(next(run_directory.glob(f"*model_{i}")),map_location="cpu"))
            agents.append(agent.eval())
        def act(agent,obs,last_action=None):
            action,_,_,_=agent.get_action_and_value(torch.tensor(obs_extractor(obs),dtype=torch.float32),deterministic=True)
            return action_extractor.make_dict(action)
        with torch.no_grad():
            score=float(eval_policies(env,agents,act))
        np.testing.assert_allclose(score,result["score"],rtol=0,atol=1e-8)
        return {"seed":result["seed"],"reloaded_score":score,"matches_recorded_score":True}
    finally:
        env.close()


def report(output):
    import matplotlib.pyplot as plt
    output = output.resolve()
    comparison = json.loads((output / "comparison.json").read_text())
    results = comparison["results"]
    if not comparison["complete_five_seed_budget"]:
        raise ValueError("The paper comparison requires five completed full-budget seeds")
    for result in results:
        if not np.isfinite(result["score"]) or not np.isfinite(result["mean_farm_power_mw"]):
            raise ValueError("Nonfinite evaluation metric")
        np.testing.assert_allclose(result["score"],
                                   result["reward_power_sum"]-result["reward_load_penalty_sum"], atol=1e-5)
        if result["physical_control_intervals"] != 149 or result["completed_training_action_rounds"] != 198656:
            raise ValueError("Unexpected evaluation horizon or training budget")
    sys.path.insert(0, str(ROOT / "external/wfcrl-benchmark/algos"))
    cwd = Path.cwd()
    try:
        os.chdir(output)
        greedy = greedy_reference(output)
        import torch
        torch.set_num_threads(1)
        checkpoint_checks=[verify_saved_checkpoint(result,output) for result in results]
        (output/"checkpoint_verification.json").write_text(json.dumps(checkpoint_checks,indent=2)+"\n")
    finally:
        os.chdir(cwd)
    scores = np.array([r["score"] for r in results])
    power = np.array([r["mean_farm_power_mw"] for r in results])
    greedy_power = greedy["mean_farm_power_mw"]
    comparison.update({
        "greedy_reference": greedy,
        "mean_farm_power_mw": float(power.mean()),
        "farm_power_gain_vs_greedy_percent": float(100*(power.mean()/greedy_power-1)),
        "absolute_mean_difference": float(scores.mean()-comparison["paper_mean"]),
        "mean_inside_paper_mean_plus_minus_reported_std": bool(abs(scores.mean()-comparison["paper_mean"]) <= comparison["paper_std"]),
    })
    (output / "comparison.json").write_text(json.dumps(comparison, indent=2)+"\n")
    with (output / "seed_results.csv").open("w", newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["seed", "score", "mean_farm_power_mw", "power_gain_vs_greedy_percent",
                         "final_yaw_1_deg", "final_yaw_2_deg", "final_yaw_3_deg", "wall_seconds"])
        for result in results:
            writer.writerow([result["seed"],result["score"],result["mean_farm_power_mw"],
                             100*(result["mean_farm_power_mw"]/greedy_power-1),
                             *result["final_yaw_deg"],result["wall_seconds"]])

    fig, axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    curves=[]
    for result in results:
        path = next((output/f"seed_{result['seed']}/runs").glob("*/eval.csv"))
        records=list(csv.DictReader(path.open()))
        xs=[int(row["index"]) for row in records]+[result["upstream_global_step"]]
        ys=[float(row["eval_score"]) for row in records]+[result["score"]]
        axes[0].plot(xs,ys,color="#197b84",alpha=.3,lw=1)
        curves.append((xs,ys))
    # All runs have identical logging schedules; retain every seed's final checkpoint.
    common_x=np.array(curves[0][0])
    for xs,ys in curves:
        np.testing.assert_array_equal(xs,common_x)
    all_y=np.array([curve[1] for curve in curves])
    axes[0].plot(common_x,all_y.mean(0),color="#197b84",lw=2,label="Reproduction mean (5 seeds)")
    axes[0].fill_between(common_x,all_y.mean(0)-all_y.std(0),all_y.mean(0)+all_y.std(0),
                         color="#197b84",alpha=.12)
    axes[0].axhspan(comparison["paper_mean"]-comparison["paper_std"],
                    comparison["paper_mean"]+comparison["paper_std"],color="#bd8138",alpha=.16,
                    label="Paper mean ± reported SD")
    axes[0].axhline(comparison["paper_mean"],color="#bd8138",lw=1,ls="--")
    axes[0].axhline(greedy["score"],color="#777777",lw=1,ls=":",label="Matched zero-yaw policy")
    axes[0].set(xlabel="Training counter (includes terminal cycles)",ylabel="Deterministic episode score",
                 title="Training and published reference")
    axes[0].legend(fontsize=8,loc="lower right")
    axes[0].ticklabel_format(axis="x",style="sci",scilimits=(3,3))

    axes[1].scatter([0]*len(scores),scores,color="#197b84",s=35,zorder=3)
    axes[1].errorbar([0,1],[scores.mean(),comparison["paper_mean"]],
                      yerr=[scores.std(),comparison["paper_std"]],fmt="_",markersize=20,
                      capsize=6,color="#242424",lw=1.5)
    axes[1].set(xticks=[0,1],xticklabels=["Reproduction", "Paper, Table 7"],
                 ylabel="Deterministic episode score",title="Final score · mean ± SD")
    axes[1].set_xlim(-.5,1.5)
    axes[1].text(0,scores.max()+2,f"{scores.mean():.2f} ± {scores.std():.2f}",ha="center")
    axes[1].text(1,comparison["paper_mean"]+comparison["paper_std"]+2,
                 f"{comparison['paper_mean']:.1f} ± {comparison['paper_std']:.1f}",ha="center")
    axes[1].set_ylim(min(scores.min(),comparison["paper_mean"]-comparison["paper_std"])-1,
                      max(scores.max(),comparison["paper_mean"]+comparison["paper_std"])+5)
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
    fig.suptitle("WFCRL IPPO · three-turbine row · FLORIS · constant 8 m/s, 270°")
    fig.savefig(output/"reproduction.png",dpi=180)
    plt.close(fig)
    print(json.dumps({key:value for key,value in comparison.items() if key != "results"},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/paper_ippo")
    report(parser.parse_args().output)
