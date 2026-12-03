# Wind farm wake steering with counterfactual IPPO

We reproduced the WFCRL constant-wind IPPO benchmark and extended it to
Scenario III, where wind changes within an episode. On Turb3Row1, we compared
shared-reward and hold-counterfactual IPPO in FLORIS and evaluated their frozen
checkpoints in FAST.Farm.

The project asks whether turbine-specific difference rewards improve the
energy–yaw trade-off and whether training on changing winds helps the policies
handle wind changes in FAST.Farm.

[Project website and interactive results](https://erictan19.github.io/wind-farm/)

## Final experiments and results

We first reproduced the paper's Scenario I result in FLORIS at 8 m/s and 270°.
The five shared-reward IPPO seeds averaged **239.49 ± 2.38** in normalized episode
score, matching the paper's **239.5 ± 2.4** to its reported precision. See the
[five-seed reproduction](results/paper_ippo/comparison.json).

The final FAST.Farm evaluation scored 45 minutes per rollout after warm-up.
The changing-wind tests used three held-out wind traces. Each metric below is
a mean per rollout. Energy is total farm generation in kWh, and yaw travel
is the sum of measured turbine motion in degrees.

| Training wind | Test wind | Matched seed–wind pairs | Shared-reward IPPO (kWh / °) | Difference-reward IPPO (kWh / °) |
| --- | --- | ---: | ---: | ---: |
| Constant | Constant at 8 m/s, 270° | 5 | 2,354.7 / 86.4 | 2,298.0 / 94.7 |
| Constant | Changing | 15 | 2,411.4 / 80.1 | 2,599.0 / 64.3 |
| Changing | Changing | 9 | 2,822.9 / 41.1 | 2,775.4 / 42.0 |

The original **64-rollout IPPO batch** includes six conventional baseline runs
on the three changing winds. Static FLORIS lookup averaged **3,020.3 kWh and
144.3°** and led on energy on each trace. Greedy alignment averaged **2,764.4 kWh
and 65.6°**.

Two additional baseline rollouts used the same 45-minute constant-wind test
at 8 m/s and 270°. Shared-reward IPPO averaged **2,354.7 kWh**, a **12.3%** gain
over greedy alignment (**2,096.1 kWh**). Static FLORIS lookup generated
**2,343.5 kWh**. The [six-controller comparison](results/wfcrl_reward_experiment_45min/constant_baselines/constant_wind_comparison.json)
reports energy and measured yaw travel for both baselines and both reward
variants of IPPO and MAPPO.

On the same held-out winds and matched seeds, changing-wind training increased
shared-reward IPPO's mean energy by **20.2%** and reduced yaw travel by **38.7°**
relative to constant-wind training. For constant-trained policies tested on
changing winds, difference rewards improved mean energy by **7.8%** and reduced
yaw travel by **15.8°** relative to shared rewards. With both policies trained on
changing winds, difference rewards yielded **1.7% less energy** and **1.0° more
yaw travel** on average. All three energy wins for difference rewards in that
comparison occurred on the trace above 270°. These results cover one layout and
three changing-wind traces.

In the 45-minute FLORIS comparisons, shared-reward IPPO also produced more
energy in both training regimes. FLORIS yaw values measure commanded target travel.

- [45-minute FAST.Farm results and paired differences](results/wfcrl_reward_experiment_45min/fastfarm_comparison.json)
- [45-minute FLORIS results for constant → constant and changing → changing](results/wfcrl_reward_experiment_45min/floris_comparison.json)
- [Final training and evaluation setup](#wfcrl-reward-experiment)
- [Earlier 30-minute custom-trainer comparison](#earlier-custom-trainer-comparison)

## Run the baseline

From this project directory:

```sh
.venv/bin/python baseline.py
```

The default is the seven-turbine Ablaincourt layout, 8 m/s wind from 270 degrees,
seed 0, and 150 recorded intervals of 60 seconds. This represents 2.5 hours of
constant steady-state operation. It does not simulate wake travel or yaw dynamics.

The completed run is saved in `results/ablaincourt_zero_yaw/`:

| Metric | Result |
| --- | ---: |
| Mean farm power | 8.534315 MW |
| Energy over 2.5 represented hours | 21.335788 MWh |
| Total yaw travel | 0 degrees |
| Recorded intervals | 150 |

This verifies the installation and greedy baseline. It is not a reproduction of
the paper's trained IPPO result. Ablaincourt uses the published layout with the
simulator's reference turbines; it is not a calibrated model of the operating farm.

Other supported runs:

```sh
.venv/bin/python baseline.py --layout Turb3_Row1
.venv/bin/python baseline.py --wind-speed 9 --wind-direction 260 --output results/ablaincourt_9ms_260deg
```

Use a separate `--output` directory to retain multiple configurations. Reusing
the same directory replaces its summary, trajectory, plot, and copied configuration.

## Outputs and units

- `summary.json`: physical metrics, run settings, exact upstream revision,
  package versions, and configuration hash.
- `trajectory.csv`: per-interval and per-turbine power in MW, yaw in degrees,
  cumulative energy in MWh, upstream reward, and upstream load proxy.
- `floris.yaml`: exact generated simulator configuration, including turbine model.
- `baseline.png`: turbine layout and power by turbine.
- `__simul__/`: generated upstream working files, ignored by Git.

Native FLORIS power is in W; WFCRL's `info["power"]` is in MW. Energy is
`sum(farm_power_mw) * interval_seconds / 3600`. Upstream reward is recorded
separately with `load_coef=1.0`; it is not energy. FLORIS's load proxy is not a
physical fatigue-damage estimate.

Upstream reset advances FLORIS once. The runner reserves one extra initialization
step so exactly 150 control intervals, excluding initialization, are saved.
The paper reproduction below preserves the upstream episode bookkeeping.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pip check
```

The tests cover energy units and the zero-power case, invalid integration inputs,
repeatable rollouts with downstream wake losses, yaw sign, hold-action reward
calculation, and wind timing. Every baseline run also checks the requested wind
conditions, zero yaw, native W-to-MW conversion, constant power under constant
inflow, and exact episode completion.

WFCRL imports MPI even for FLORIS. In a restricted Codex sandbox, MPI initialization
fails with `OFI call ep_enable failed ... Operation not permitted`; run with the
requested approval or run these commands in your normal terminal.

## Recreate the environment

Tested on macOS arm64 with Python 3.11.14. Teammates can first clone this project:

```sh
git clone --branch codex/counterfactual-ippo https://github.com/EricTan19/wind-farm.git
cd wind-farm
```

From the project directory, clone the upstream source if `external/wfcrl-env`
does not already exist:

```sh
git clone https://github.com/ifpen/wfcrl-env.git external/wfcrl-env
git -C external/wfcrl-env checkout 6634d468c12d00d8d6b0950684bcd67a55f02551
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-deps -r requirements-lock.txt
```

`requirements-lock.txt` records the installed versions and pins the OpenFAST
toolbox source dependency. Install the lock with `--no-deps` because it lists the
transitive dependencies explicitly and WFCRL declares an unpinned URL for the
same OpenFAST toolbox. The MPICH wheel provides MPI for the steady-state setup.
NumPy is pinned to 1.26.4 for the older FLORIS stack.

## Reproduce the paper's IPPO experiment

The first target is Table 7: IPPO trained and evaluated on Turb3Row1 with FLORIS,
Wind Scenario I. The paper reports an episode score of 239.5 ± 2.4 over five
training seeds after a nominal 200,000-step budget. This is a normalized reward
with a load penalty, not MWh and not a percentage energy gain.

The completed five-seed reproduction gives **239.4942 ± 2.3796**, rounding to
the paper's **239.5 ± 2.4**. The mean differs by -0.0058 score units (-0.0024%).
The ± value here is the population SD across seeds 0–4; the sample SD is 2.6604
and is also saved. The matched zero-yaw score is 203.3241.

Mean farm power across the five learned rollouts is 2.85434 MW, compared with
2.37672 MW for zero yaw, a 20.10% gain under this constant-inflow FLORIS case.
This is a separate physical metric and is not the paper's dynamic transfer result.
Both upstream source trees remained unmodified. All five saved checkpoints were
reloaded and their deterministic scores matched the recorded final scores.

| Seed | Final score |
| --- | ---: |
| 0 | 241.594391 |
| 1 | 241.234941 |
| 2 | 241.475130 |
| 3 | 236.568441 |
| 4 | 236.598271 |

See `results/paper_ippo/reproduction.png`, `comparison.json`, `seed_results.csv`,
and `checkpoint_verification.json`. This reproduces one Table 7 FLORIS result;
the FAST.Farm runs in this project are separate transfer experiments.

The reproduction uses the authors' separate benchmark repository at commit
`21ed167cdfa3bca60cad28b01bff008654e16983`, with the same environment revision
as the installed baseline. Both upstream repositories remain unmodified.

```sh
git clone https://github.com/ifpen/wfcrl-benchmark.git external/wfcrl-benchmark
git -C external/wfcrl-benchmark checkout 21ed167cdfa3bca60cad28b01bff008654e16983
.venv/bin/python -m pip install --no-deps -r requirements-reproduction-lock.txt
.venv/bin/python reproduce_paper.py --seeds 0 1 2 3 4 --timesteps 200000 --jobs 5
.venv/bin/python report_reproduction.py
```

Use the clone command only when the benchmark directory is absent. Five jobs
were chosen for this 14-core machine; reduce `--jobs` on smaller machines. Each
worker uses one Torch thread and disables online experiment tracking. No WandB
account or external compute service is used.

The launcher executes the original `baseline_ippo.py` through `runpy`, then runs
an additional deterministic evaluation of each final policy. It preserves the
published optimizer settings, network sizes, 8 m/s inflow at 270 degrees,
`load_coef=1`, and the authors' horizon and action bookkeeping. Unlike the
installation baseline, it does not add a control interval to compensate for reset:
the upstream 150-step episode contains 149 physical control transitions. The
upstream training loop floors the nominal budget to 97 batches of 2,048 action
rounds (198,656 rounds) and also increments its logging counter for terminal
agent cycles. Provenance records both counts.

Outputs in `results/paper_ippo/` include final policy checkpoints, training curves,
all five seed scores, per-interval evaluation traces, and exact source/dependency
versions. The report uses the final checkpoint for every seed, with no selection
of a best seed or best evaluation checkpoint. It reports both population and
sample standard deviations. It also evaluates a matched zero-yaw policy and
checks that the independently reconstructed reward terms sum to the reported score.

A short pipeline test is available separately:

```sh
.venv/bin/python reproduce_paper.py --seeds 0 --timesteps 2048 --jobs 1 --output results/paper_ippo_smoke
```

The 2,048-step run verifies execution and accounting; it is not a reproduction
of the 200,000-step published result.

The official PyTorch 2.0.1 macOS arm64 wheel has an internal WHEEL tag declaring
x86-64. Consequently `pip check` reports a platform-tag mismatch in this training
environment. The installed `_C` binary is verified as Mach-O arm64 and the
training pipeline executes successfully. Package metadata has not been modified.

## Earlier custom-trainer comparison

This exploratory comparison used a custom IPPO trainer and 30 scored minutes
per FAST.Farm rollout after five minutes of warm-up. The two IPPO variants
used three matched training seeds across three held-out winds. The two
deterministic baselines ran once per wind, for **24 rollouts** in total.

| Controller | Mean farm energy | Mean measured yaw travel |
| --- | ---: | ---: |
| Greedy wind alignment | 1,842.4 kWh | 52.6° |
| Static FLORIS lookup | **1,958.5 kWh** | 97.7° |
| Shared-reward IPPO | 1,865.5 kWh | **24.5°** |
| Counterfactual IPPO | 1,902.3 kWh | 53.5° |

Counterfactual IPPO generated **1.98% more energy** than shared-reward IPPO with
**29.0° more measured yaw travel**. It won six of nine matched comparisons on
energy and lost for all three seeds on the trace that crossed 270°. In
steady-state FLORIS it generated **2.55% more energy** across three seeds and
12 held-out winds. In four matched FAST.Farm move-versus-hold replays from one
wind and policy seed, the energy ranking of each pair held when extending the
scored interval from one minute to five.

- [Custom-trainer FAST.Farm results and paired differences](results/counterfactual_ippo/native_multiseed/comparison.json)
- [Custom-trainer FLORIS results](results/counterfactual_ippo/floris_comparison.json)
- [Crossing replay results](results/counterfactual_ippo/crossing_yaw_neighbors/comparison.json)
- [Load-aware lookup sensitivity test](results/counterfactual_ippo/load_aware_lookup/comparison.json)

### Custom-trainer method

Every minute, each actor observes its current yaw target, remaining turn
allowance and the common upstream wind estimate, then proposes a yaw increment.
The projection limits targets to ±25° around 270°, increments to ±5° per
decision and cumulative commanded travel to 0.03° per second per turbine.
Turning alters future headings and wake conditions. FAST.Farm simulates the
actuator motion and wake propagation that a steady-state lookup omits.

Both IPPO variants use the same architecture, training budget, wind draws and
power-and-load reward calculation. For each turbine, counterfactual IPPO
subtracts the predicted reward if it held its previous yaw target while the
other two applied their chosen targets. The hold evaluations use the
FLORIS-derived training grid. SMARTEOLE wind observations from the pinned
WFCRL benchmark supply the inflow. Bearings are shifted into the row sector,
and the simulator computes the power response to each controller's commands.
The archived [training protocol](results/counterfactual_ippo/protocol.json)
records the exact data split, constraints and input hashes.

All 24 rollouts obeyed the commanded heading, increment, and travel bounds.
Measured yaw rate exceeded the 0.3°/s demand in 21 runs and peaked at 0.4705°/s.
The blade-root load indicator is a comparison metric. Fatigue limits were
outside the evaluation scope.

## Set up FAST.Farm on Apple Silicon

From the repository root, follow [Recreate the environment](#recreate-the-environment)
for Python 3.11 and the pinned `external/wfcrl-env` checkout. Clone the benchmark
at the revision listed in [the paper reproduction setup](#reproduce-the-papers-ippo-experiment)
and install `requirements-reproduction-lock.txt` for PyTorch and the simulator
Python dependencies. The native setup below requires an arm64 Conda installation
and Apple's Command Line Tools (`xcode-select --install` if missing).

```sh
conda create --yes --prefix "$PWD/external/fastfarm-runtime" \
  --file requirements-fastfarm-osx-arm64.txt
conda run --prefix "$PWD/external/fastfarm-runtime" \
  "$PWD/.venv/bin/python" scripts/build_fastfarm_controllers.py
```

The Conda lock installs OpenFAST 3.5.3, MPICH 5.0.2 and GNU Fortran. The build
script applies the controller patches to copies of the pinned WFCRL Fortran
sources, then compiles with that runtime's `mpifort`. It clamps yaw-rate
demand, initializes MPI command buffers, and removes a write to an unused
global output. It records source and binary hashes in
`external/fastfarm-controllers/build.json`. The generated libraries retain the
`.dll` names expected by the WFCRL input files and contain native macOS code.
The runtime and generated case files are local to each checkout.

In a regular terminal that permits local MPI connections, check the install
with a saved counterfactual checkpoint. This runs a 30-second warmup and scores
one minute using the published crossing wind.

```sh
export FI_PROVIDER=tcp FI_TCP_IFACE=lo HYDRA_IFACE=lo0 MPIR_CVAR_OFI_SKIP_IPV6=1
.venv/bin/python run_counterfactual_fastfarm.py \
  --smoke --worker crosses_270 difference_reward
```

The smoke report is written to
`results/counterfactual_ippo/native/crosses_270/smoke/summary.json`.

## Rerun the custom-trainer comparison

Use a fresh output directory to preserve the archived results and their
original runtime hashes. To evaluate the saved policies, copy the published
training inputs and checkpoints. Run the initial four controllers, then add
the two remaining training seed pairs. The extension reuses the deterministic
baseline runs and writes the combined report.

```sh
saved=results/counterfactual_ippo
rerun=$(mktemp -d)
mkdir -p "$rerun/native"
cp "$saved"/{protocol.json,floris_comparison.json,lookup.json,training_grid.npy,training_winds.npy} "$rerun/"
cp -R "$saved/training" "$rerun/"
for regime in crosses_270 above_270 below_270; do
  mkdir -p "$rerun/native/$regime"
  cp "$saved/native/$regime/direction.wnd" "$rerun/native/$regime/"
done
.venv/bin/python run_counterfactual_fastfarm.py --output "$rerun"
.venv/bin/python run_counterfactual_fastfarm_multiseed.py --output "$rerun"
```

The combined results are in `$rerun/native_multiseed/comparison.json`.
To retrain both IPPO variants from scratch, run
`.venv/bin/python train_counterfactual_ippo.py --output results/retrained` and use
that directory for both dynamic evaluation commands. Full rollouts take
substantially longer than the smoke check.

## WFCRL reward experiment

This experiment runs the pinned WFCRL IPPO trainer on Turb3Row1. It reuses the
five reproduced fixed-wind shared-reward checkpoints at 8 m/s and 270°.
It trains five fixed-wind difference-reward runs and three matched pairs under
changing wind. All new runs use the paper's nominal 150-step horizon and
200,000-step budget. The difference reward subtracts the reward for holding
one turbine's previous yaw target while preserving the other turbines' applied
targets and that step's wind. An independent FLORIS solver scores the hold.

The changing-wind training episodes use contiguous SMARTEOLE records from
before 2018. The protocol reserves 2018 winds for training-time checks and
uses three 2019 wind sequences in the final FLORIS and FAST.Farm evaluations.
Within each matched seed, both variants use the same training wind windows
and WFCRL settings. Each policy observes its turbine's wind speed, wind
direction, and last commanded yaw target.
The native experiment includes 10 fixed-wind benchmark rollouts, 30
changing-wind transfer rollouts using the fixed-wind-trained policies, and
24 rollouts comparing the changing-wind-trained policies with static FLORIS
lookup and greedy alignment. The fixed-wind benchmark uses 3-second policy
decisions after a 30-second warm-up. The changing-wind tests use 60-second
policy decisions after a five-minute warm-up, with the same yaw command
limits for every controller in those tests.

The published checkpoints and reports are included. Give the trainer a fresh
output directory when training the WFCRL variants from scratch.

```sh
training_rerun=$(mktemp -d)
.venv/bin/python train_wfcrl_reward_experiment.py --output "$training_rerun" --jobs 6
```

The 45-minute FAST.Farm wrapper uses the archived checkpoints and lookup.
The command below repeats that evaluation in a fresh output directory.

```sh
evaluation_rerun=$(mktemp -d)
export FI_PROVIDER=tcp FI_TCP_IFACE=lo HYDRA_IFACE=lo0 MPIR_CVAR_OFI_SKIP_IPV6=1
.venv/bin/python run_wfcrl_reward_fastfarm_45min.py --output "$evaluation_rerun" --jobs 4 --threads 3
```

The evaluator uses 900 decisions for the constant-wind benchmark and 45 for
the changing-wind tests. Each changing wind starts at the same recorded time as
in the 30-minute WFCRL batch and includes measured records at minutes 30 and
40. The [archived FAST.Farm protocol](results/wfcrl_reward_experiment_45min/fastfarm_protocol.json)
records the runtime and controller build. The wrapper checks the original
runtime hash and build metadata, including absolute paths. Use
`--prepare-only` to check whether your installation can rerun that archive.

The repository includes checkpoint files, training curves, wind inputs,
protocols, and result summaries. Raw simulator output and logs are generated
locally during an experiment.

## Matched MAPPO follow-up

MAPPO uses the same training wind windows, hold-action reward, and seeds as
the final IPPO experiment. Both MAPPO variants use the same centralized critic
with one return prediction per turbine. The training patch pools valid reward
samples across turbines for normalization and captures the last transition
before bootstrapping. Normalization uses a fresh tensor for each update and
zeros the padding beyond the last transition. The actors still use
turbine-local observations.

Start all 16 MAPPO training runs in FLORIS with six parallel jobs:

```sh
.venv/bin/python train_wfcrl_mappo_experiment.py --jobs 6
```

After training, run the matched FAST.Farm evaluation:

```sh
export FI_PROVIDER=tcp FI_TCP_IFACE=lo HYDRA_IFACE=lo0 MPIR_CVAR_OFI_SKIP_IPV6=1
caffeinate -i .venv/bin/python run_wfcrl_mappo_fastfarm_45min.py --jobs 4
```

The evaluator runs 58 new learned-policy rollouts and reuses the six verified
greedy and lookup runs from the IPPO report. The same commands resume from
completed checkpoints and rollouts. Both commands accept `--prepare-only` to
check the protocol. Training and evaluation write to
`results/wfcrl_mappo_experiment_45min/`. The `architecture_comparison.json`
report compares the effect of difference reward within each algorithm for
energy and measured yaw travel on the same seed–wind pairs.

## Sources

- [WFCRL paper](https://arxiv.org/abs/2501.13592)
- [WFCRL environment source](https://github.com/ifpen/wfcrl-env)
- [Separate benchmark and training code](https://github.com/ifpen/wfcrl-benchmark)
