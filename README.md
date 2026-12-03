# Wind farm wake steering with counterfactual IPPO

We reproduced the WFCRL constant-wind IPPO benchmark and extended it to
Scenario III, where wind changes within an episode. On Turb3Row1, we compared
shared-reward and hold-counterfactual IPPO in FLORIS and evaluated their frozen
checkpoints in FAST.Farm.

## Scenario III results

The final FAST.Farm evaluation used three held-out winds and 45 scored
minutes per rollout. Changing-wind-trained shared-reward IPPO averaged
2,822.9 kWh and 41.1° of measured yaw travel. Difference-reward IPPO averaged
2,775.4 kWh and 42.0°. The static FLORIS lookup produced 3,020.3 kWh with
144.3° of yaw travel.

- [45-minute FAST.Farm results and paired differences](results/wfcrl_reward_experiment_45min/fastfarm_comparison.json)
- [45-minute FLORIS results](results/wfcrl_reward_experiment_45min/floris_comparison.json)
- [WFCRL reward experiment setup](#wfcrl-reward-experiment)

## Earlier custom-trainer comparison

The four controllers ran on the same three held-out, changing-wind sequences.
Each run scored 30 minutes after a five-minute warmup. The two IPPO variants
used three matched training seeds each. The two deterministic baselines ran
once per wind, for **24 rollouts** in total.

| Controller | Mean farm energy | Mean measured yaw travel |
| --- | ---: | ---: |
| Greedy wind alignment | 1,842.4 kWh | 52.6° |
| Static FLORIS lookup | **1,958.5 kWh** | 97.7° |
| Shared-reward IPPO | 1,865.5 kWh | **24.5°** |
| Counterfactual IPPO | 1,902.3 kWh | 53.5° |

Counterfactual IPPO generated **1.98% more energy** than shared-reward IPPO with
**29.0° more measured yaw travel** per run on average. It won six of nine
matched seed–wind comparisons on energy. It lost on the wind that crossed the
turbine-row alignment for all three seeds. Versus greedy alignment, it generated
**3.26% more energy** with 0.9° more yaw travel. Static lookup produced the most
energy on each wind. The three wind sequences support a comparison for these
conditions, with limited evidence for generalization.

In steady-state FLORIS, counterfactual IPPO generated **2.55% more energy** than
shared-reward IPPO across three seeds and 12 held-out winds. In four paired
FAST.Farm replays around the crossing, scoring five minutes instead of one
captured downstream power differences and preserved all four move-versus-hold
energy rankings. The replay used one wind and one policy seed.

- [Custom-trainer FAST.Farm results and paired differences](results/counterfactual_ippo/native_multiseed/comparison.json)
- [Steady-state results](results/counterfactual_ippo/floris_comparison.json)
- [Crossing replay results](results/counterfactual_ippo/crossing_yaw_neighbors/comparison.json)
- [Load-aware lookup sensitivity test](results/counterfactual_ippo/load_aware_lookup/comparison.json)
- [Five-seed WFCRL paper reproduction](results/paper_ippo/comparison.json)

The dynamic comparison integrates measured generator power over the scored
window and sums measured yaw travel over all three turbines. All 24 rollouts
obeyed the commanded heading, increment and travel bounds. The 0.3°/s yaw rate
demand was exceeded by measured motion in 21 runs, with a peak of 0.4705°/s.
The blade-root load indicator is a comparison metric. Fatigue limits were
outside the evaluation scope.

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
step so exactly 150 control intervals, excluding initialization, are saved. This
adapter is intentionally separate from a future reproduction of the paper's
original evaluation protocol. The upstream source is unmodified.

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
git clone https://github.com/EricTan19/wind-farm.git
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
FAST.Farm, other layouts, and Wind Scenario II have not been reproduced.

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

## Counterfactual IPPO method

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

## Rerun the matched comparison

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
The native experiment includes 10 fixed-wind benchmark rollouts, 30
changing-wind transfer rollouts using the fixed-wind-trained policies, and
24 rollouts comparing the changing-wind-trained policies with static FLORIS
lookup and greedy alignment. The fixed-wind benchmark uses 3-second policy
decisions. The changing-wind tests use 60-second policy decisions in FAST.Farm
and the same yaw limits for every controller.

```sh
.venv/bin/python train_wfcrl_reward_experiment.py --jobs 6
export FI_PROVIDER=tcp FI_TCP_IFACE=lo HYDRA_IFACE=lo0 MPIR_CVAR_OFI_SKIP_IPV6=1
.venv/bin/python run_wfcrl_reward_fastfarm_45min.py --jobs 4 --threads 3
```

The final evaluator reuses the saved checkpoints and lookup. It uses 900
three-second decisions for the constant-wind benchmark and 45 one-minute
decisions for the changing-wind tests. Each changing wind starts at the
same recorded time as the 30-minute test and includes measured records at
minutes 30 and 40. The 64 rollouts write to
`results/wfcrl_reward_experiment_45min/`. Use `--prepare-only` to verify
the inputs before running FAST.Farm. Keep the pinned runtime and controller
build referenced by the archived protocol for exact reruns.

The repository includes checkpoint files, training curves, wind inputs,
protocols, and result summaries. Raw simulator output and logs are generated
locally during an experiment.

## Run Ablaincourt on Windows

Use 64-bit Python 3.11, the pinned WFCRL environment and benchmark checkouts
above, and FLORIS 3.5 with NumPy 1.26.4. The macOS lockfiles include
platform-specific packages. Use Intel MPI for the Windows Python environment.

```powershell
python -m pip install "impi-devel==2021.19.3" "mpi4py==4.1.2"
New-Item -ItemType Directory -Force external/fastfarm-runtime/bin
curl.exe -fL https://github.com/OpenFAST/openfast/releases/download/v3.5.3/FAST.Farm_x64.exe -o external/fastfarm-runtime/bin/FAST.Farm-original.exe
python scripts/build_fastfarm_controllers.py --gfortran external/mingw64/bin/gfortran.exe
```

Extract the [WinLibs x64 GNU Fortran distribution](https://github.com/brechtsanders/winlibs_mingw/releases/tag/16.2.0posix-23.1.3-14.0.0-ucrt-r3)
into `external` before building. The builder uses the Intel MPI SDK from the
active Python environment, records the controller and runtime hashes, and
increases the local executable's stack reservation for the Ablaincourt grid.

Run the unit tests and the zero-yaw FLORIS check, then use the Ablaincourt training
directory for the steady-state and native evaluations. Use fresh output
directories for a new simulator build.

```powershell
python -m unittest discover -s tests -v
python baseline.py --layout Ablaincourt --output results/ablaincourt/zero_yaw
python train_wfcrl_reward_experiment.py --layout Ablaincourt --jobs 6
python run_ablaincourt_floris.py
python run_wfcrl_reward_fastfarm_45min.py --training-output results/ablaincourt/wfcrl_reward_experiment --output results/ablaincourt/wfcrl_reward_experiment_45min_fastfarm --jobs 4 --threads 1
```

Add `--smoke` to the FAST.Farm command for a 60-second fixed-wind policy check.
The full native batch writes comparable energy and measured yaw travel to
`fastfarm_comparison.json`. FLORIS reports yaw-target travel separately.

### Ablaincourt presentation results

The seven-turbine experiment completed 16 training runs and all 64 FLORIS
rollouts. The archived FAST.Farm snapshot contains 57 of 64 verified rollouts
and records the seven missing cases. The IPPO figures pair policies by seed
and wind within each training regime.

- [FAST.Farm changing-wind comparison](results/ablaincourt/figures/fastfarm_changing_wind.pdf)
- [FAST.Farm paired reward comparison](results/ablaincourt/figures/fastfarm_paired_reward_effect.pdf)
- [FLORIS changing-wind comparison](results/ablaincourt/figures/floris_changing_wind.pdf)
- [Verified FAST.Farm snapshot](results/ablaincourt/figures/fastfarm_snapshot.json)

Regenerate the figures from the archived reports with
`python plot_ablaincourt_results.py`.

## Sources

- [WFCRL paper](https://arxiv.org/abs/2501.13592)
- [WFCRL environment source](https://github.com/ifpen/wfcrl-env)
- [Separate benchmark and training code](https://github.com/ifpen/wfcrl-benchmark)
