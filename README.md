# Wind farm wake steering baseline

The first working baseline is a zero-yaw policy in WFCRL with FLORIS 3.5.
It starts all turbines at zero yaw and sends zero yaw increments throughout a
constant-inflow episode. Python dependencies are installed locally in `.venv`.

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

All three tests passed: energy integration and its zero-power limit, rejection of
invalid integration inputs, and reproducible three-turbine rollouts with downstream
wake losses. Every baseline run also checks the requested wind conditions, zero
yaw, native W-to-MW conversion, constant power under constant inflow, and exact
episode completion.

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
.venv/bin/python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` records the installed versions and pins the OpenFAST
toolbox source dependency. `requirements.txt` is the shorter, less restrictive
dependency specification. The MPICH wheel provides MPI locally without changing
the system's MPI installation. NumPy is pinned to 1.26.4 for the older FLORIS stack.

## Dynamic baseline status

FAST.Farm has not been built or run. Its bundled controller libraries are Windows
x86-64 DLLs, which cannot run on this Apple Silicon machine. The upstream native
build uses Conda's OpenFAST 3.5.3 plus CMake, a Fortran compiler, and compatible
MPI libraries; CMake and a Fortran compiler are not currently on PATH.

The next milestone is a native FAST.Farm build and a zero-yaw dynamic rollout.
FLORIS results above establish the steady-state installation baseline only.

## Explore wake steering

`visualize_wakes.py` generates hub-height wind-speed fields and per-turbine powers
for turbine 1 yaw offsets from -30 to +30 degrees in 5-degree steps. It uses the
saved baseline configuration for Ablaincourt and an additional aligned three-turbine
layout. All other turbines stay at zero yaw. Generate the data with:

```sh
.venv/bin/python visualize_wakes.py
```

The interactive view in the chat uses `results/wake_data.json`. Its zero-yaw
Ablaincourt powers are checked against the completed baseline. Wind-speed fields
are sampled on a 160 by 72 grid at 90 m and quantized to approximately 0.035 m/s;
power calculations use the original turbine-grid solver. Changing the slider
selects a precomputed steady-state solution, not a transient simulation or an
actuator-constrained trajectory. This one-turbine sweep is not a farm-wide optimizer.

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
.venv/bin/python -m pip install -r requirements-reproduction-lock.txt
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

## Sources

- [WFCRL paper](https://arxiv.org/abs/2501.13592)
- [WFCRL environment source](https://github.com/ifpen/wfcrl-env)
- [Separate benchmark and training code](https://github.com/ifpen/wfcrl-benchmark)
