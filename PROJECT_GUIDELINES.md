# IFT6162: Final Project Guidelines (Fall 2026)

---

## Part 1: Course Project Overview

### Control a Real System
Select a real-world system from the engineering or scientific literature. Implement the baseline controller that human operators or industry standards currently rely on, then demonstrate where and how learning-based control delivers superior performance.

> **Key Rule**: No toy benchmarks. Atari, MuJoCo, standard Gym environments, and toy robotics are strictly excluded. Ground your project in literature with verified physical models or empirical data.

---

### The project in one minute

1. **Pick a real system**  
   Start from a paper in the control or domain literature that gives you a model or data, and numbers to compare against.
2. **Write it as a control problem**  
   Specify what the policy observes, what it can change and when, and how actions affect later states or information: 
   $$x_{t+1} = f(x_t, u_t, w_t)$$
   Define a horizon objective and constraints. Explain why solving each decision independently would miss something.
3. **Implement a baseline**  
   The published controller, a PID, a rule, or a myopic policy. Compare policies with the same observations and constraints. A perfect-foresight schedule is a hindsight bound.
4. **Let learning do real work**  
   A learned model inside MPC, a value function, a policy amortized from a solver, offline RL from logs, a forecast trained for the decision. Evaluate the decisions it changes over full trajectories; prediction accuracy or a one-off ranking alone is not enough.
5. **Trustworthy Validation**  
   Check units, limiting cases and a reproduced result, then compare horizon cost and constraint violations on unseen conditions. Logged outcomes alone cannot score actions that were never taken: use a justified action-response simulator or defensible off-policy evaluation, and state the assumptions.

---

### Deliverables & Grading

The final project constitutes **30%** of the total course grade.

#### Deliverables
- **Code Repository**: Clean, well-documented repository with reproduction instructions, a clear `README.md`, and automated test suites.
- **Project Website**: Single-page interactive showcase featuring at least one dynamic interactive figure.
- **Poster & Oral Defense**: Physical poster presented during the Mila poster session with an oral defense by all team members.

#### Grading Rubric
| Evaluation Criterion | Weight | Focus Areas |
| :--- | :---: | :--- |
| **Real-World Grounding** | **25%** | Problem realism, fidelity to literature, valid data/simulator grounding. |
| **Control Formulation** | **25%** | Mathematical rigor: state-action definition, constraints, horizon objective, dynamics modeling. |
| **Technical Quality** | **25%** | Soundness of implementation, baseline validation, test coverage, fair evaluation protocols. |
| **Creativity & Insight** | **15%** | Novelty in applying learned components where classical control falls short. |
| **Communication** | **10%** | Quality of poster presentation, live pitch, and interactive project website. |

---

## Part 2: Selected Topic — Wind-Farm Wake Steering

### Overview & Motivation
When upstream wind turbines extract energy, they cast aerodynamic wakes (slower, turbulent wind) onto downstream turbines. By intentionally introducing small yaw offset angles ($\gamma$) to upstream turbines, their wakes can be deflected away from downstream rows. This cooperative control increases net farm-level energy production from existing turbine assets without hardware modifications.

- **Impact & Value**: Clean energy boost; software-only upgrade delivering immediate revenue to wind-farm operators.
- **Timescale**: Control decisions occur on the order of seconds to minutes.
- **Complexity**: Non-trivial spatiotemporal wake delays, non-stationary atmospheric conditions, and strict mechanical fatigue constraints.

---

### Literature & Foundations
- **WFCRL Environment**: Bizon Monroc et al. (2024), *NeurIPS Datasets & Benchmarks*.
- **WindGym**: *Journal of Open Source Software (JOSS)*, 2026.
- **Simulation Backends**: `wfcrl-env`, **FLORIS** (NREL steady-state wake model), and **FAST.Farm** (NREL dynamic aeroelastic wake simulator).

---

### Mathematical & Control Problem Formulation

```
                 Wind Inflow w_t
                      ───►
      ┌────────────┐         Wake Deflection         ┌────────────┐
      │ Upstream   │ ──────────────────────────────► │ Downstream │
      │ Turbine T1 │       (Advection Delay τ)       │ Turbine T2 │
      └────────────┘                                 └────────────┘
        Yaw: γ_1                                       Yaw: γ_2
```

- **State & Observations ($x_t$ / $o_t$)**:
  - Current turbine yaw orientations $\gamma_{i,t}$.
  - Estimated or measured wind conditions (inflow speed $v_t$, wind direction $\theta_t$, turbulence intensity).
  - Spatial/temporal wake evolution state.
- **Control Action ($u_t$)**:
  - Commanded yaw setpoint adjustments $\Delta \gamma_{i,t}$ across control intervals (e.g., 60-second intervals).
- **System Dynamics ($x_{t+1} = f(x_t, u_t, w_t)$)**:
  - **Actuator Dynamics**: Mechanical yaw motors adjust orientation gradually at bounded slew rates ($|\dot{\gamma}| \le \dot{\gamma}_{\max}$).
  - **Wake Advection**: Wake deflection and velocity deficits travel downstream at wind advection speed (transport delay $\tau$).
  - *Note*: Static steady-state models (e.g., basic FLORIS) ignore these delays; real evaluation requires dynamic wake handling.
- **Objective & Constraints**:
  - **Maximize Farm Energy**: $\max_{\{u_t\}} \sum_{t=0}^{T} P_{\text{farm}}(x_t, u_t, w_t) \Delta t$
  - **Actuator Limits**: Slew rate limits and total yaw travel budgets.
  - **Structural Fatigue Constraints**: Penalize mechanical loads, excessive cycle switching, and yaw travel.

---

### Baseline & Learning Strategies

#### Baselines
1. **Greedy Baseline**: Zero-yaw offset ($\gamma_i = 0^\circ$), where each turbine naively points directly into the mean inflow.
2. **Static Look-up Table (FLORIS)**: Offline pre-computed steady-state optimal yaw schedule indexed by wind speed and direction.

#### Learning Approaches
- **Approach A (Learned Dynamics / MPC)**: Train a transient surrogate model from high-fidelity simulations (FAST.Farm) to predict dynamic wake propagation, embedded within a receding-horizon Model Predictive Controller (MPC).
- **Approach B (Deep Reinforcement Learning)**: Train an RL policy (e.g., IPPO / SAC) incorporating temporal memory to handle wake travel delays and actuator rate limits under shifting wind directions.
- **Evaluation Requirement**: Compare cumulative energy gains and mechanical yaw travel over non-stationary wind episodes against the static FLORIS lookup baseline.

---

### Roadmap: First Two Weeks (According to the)

- [ ] **Milestone 1**: Install environment (`wfcrl-env`, FLORIS) and run the zero-yaw baseline end-to-end.
- [ ] **Milestone 2**: Reproduce at least one published benchmark result before modifying code or architectures.
- [ ] **Milestone 3**: Isolate exactly how learned components modify control decisions, setting up identical observation, disturbance, and constraint test benches for evaluation.

---

### Recommended Reading
1. *Model Interfaces and Learned Components*
2. *Controlled Systems: Boundaries, States, and Actions*
