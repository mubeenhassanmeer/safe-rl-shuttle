# Safe learning-based control of a pallet shuttle under unknown rail friction

MPC baseline, PPO policy and a safety filter for point-to-point travel of a rail-guided pallet shuttle with **unknown rail friction (mu = 0.15-0.60) and unknown payload (0-150 kg)**. Built on the MuJoCo model and closed-form load-transfer analysis from [shuttle-sim-study](https://github.com/mubeenhassanmeer/shuttle-sim-study). **Simulation only.** All numbers below are produced by the code in this repo (`results/`).

![traces](figures/fig1_traces.png)

## Problem
Drive D in [0.8, 3] m and stop on target (|error| < 2 cm, |v| < 2 cm/s, 10 s horizon). A command above the wheel/rail traction limit makes the driven wheels slip (constraint violation, and the realised acceleration drops). The traction limit depends on the hidden mu and payload, and ranges from about 0.8 to 1.65 m/s^2 over the test range, while the controllers may command up to 1.5 m/s^2. Tipping was shown in the earlier study to be far from binding (onset >= 4.4 m/s^2), so slip and overshoot are the safety constraints here.

## Methods
| Component | What it is |
|---|---|
| `src/env.py` | Fast reduced env (Gymnasium): point mass, torque and traction limits from the closed-form model, slip -> kinetic friction (0.75x). Hidden mu/payload/D per episode. |
| `src/mpc.py` | Receding-horizon MPC (N=40, 50 ms), double integrator with input bounds, solved as bounded least squares (SciPy). |
| `src/train_ppo.py` | PPO (stable-baselines3, 2x128 MLP, 1.5 M steps, ~5-6 min CPU). Slip is only a soft penalty. Observation includes last command, realised acceleration and slip flag. |
| `src/safety.py` | Safety filter: clips to worst-case traction limits and enforces a one-step-ahead stopping-distance barrier (`v'^2 / 2A_b <= e'`, 10 % margin). Minimal-modification (closest admissible acceleration). Guarantee holds **under the assumption mu >= 0.15, payload in [0, 150] kg**. |
| `src/mujoco_transfer.py` | Same controllers on the Project-1 MuJoCo shuttle (wheel torque control, soft contact friction). |

Controllers: MPC-nominal (tuned for mu=0.4, 100 kg), MPC-robust (worst-case limits), MPC-oracle (knows hidden mu; reduced env only, upper bound), PPO, PPO + filter at deployment, PPO trained with the filter in the loop, MPC-nominal + filter.

## Results (held-out seeds, never used in training)
**Reduced model, 300 episodes, random mu/payload/D** (`results/eval_summary.md`)

| Controller | Episodes with slip | Overshoot (mean, mm) | Time to arrive (s) |
|---|---|---|---|
| MPC-nominal | 48.7 % | 60.0 | 4.12 |
| MPC-robust | 0 % | 0.1 | 3.90 |
| MPC-oracle | 0 % | 0.0 | 3.75 |
| PPO | 16.7 % | 11.0 | 4.07 |
| PPO + filter (deploy only) | 0 % | 0.1 | 4.02 |
| PPO shielded-trained + filter | 0 % | 0.1 | 3.26 |
| MPC-nominal + filter | 0 % | 0.0 | 4.04 |

At mu = 0.15 (worst case) MPC-nominal slips in 100 % of episodes with ~0.30 m overshoot and PPO slips in 100 % (overshoot ~9 mm); every filtered controller has no slip.

**Project-1 MuJoCo model, 63 episodes (60 random + 3 low-friction stress cases)** (`results/mujoco_summary.md`)

| Controller | Episodes with slip | Overshoot (mean, mm) | Time to arrive (s) |
|---|---|---|---|
| MPC-nominal | 38.1 % | 104.6 | 4.11 |
| MPC-robust | 1.6 % | 0.0 | 3.97 |
| PPO | 22.2 % | 10.5 | 4.08 |
| PPO + filter (deploy only) | 0 % | 0.1 | 4.08 |
| PPO shielded-trained + filter | 0 % | 0.1 | 3.33 |
| MPC-nominal + filter | 1.6 % | 0.0 | 4.11 |

The reduced-model results largely carry over to MuJoCo. The safety filter removed slip for the PPO policies. The one remaining slip episode for MPC-robust and MPC-nominal+filter (1 of 63) shows the closed-form traction limit is slightly optimistic against MuJoCo's contact model in some case; I did not investigate which.

![bars](figures/fig_mujoco.png)

## Honest limitations
- **This is a small, essentially solved control problem** (a double integrator with an unknown input bound). The filter's barrier is close to a time-optimal law under worst-case limits, and the shielded-trained policy rides the filter's limits (the filter intervenes at every step; see `interventions` in `results/eval_summary.csv`). So the "PPO shielded-trained" speed advantage mostly comes from the filter, **not from learning**. The honest takeaway is: *the unfiltered controllers (MPC tuned to nominal friction, PPO) slip on low-friction rails, and the filter removes this at no visible cost in arrival time*; it is not that RL beats MPC. (MPC-oracle is a soft-weighted MPC, not a time-optimal controller, so it is not a lower bound on arrival time; the filter's barrier law arrives sooner.)
- The filter guarantee is only as good as the assumed friction bound and the closed-form traction model; it is not a formal proof for the MuJoCo plant (1 slip episode above).
- Single training seed per policy. No confidence intervals on training variance; the evaluation uses 300 / 63 episodes.
- The "slip" metric in MuJoCo uses a 10 % slip-ratio threshold; in the reduced env it is the closed-form limit.
- MuJoCo evaluation is still simulation; **no hardware**. The friction is hidden from controllers but drawn from the range I chose.
- No online friction estimation (an adaptive filter would recover the performance lost to the worst-case bound); not implemented.
- Success (final |error| < 2 cm after 10 s) is 100 % for every controller, so it does not discriminate; the table reports slip, overshoot and arrival time instead.

## Reproduce
```
pip install -r requirements.txt
cd src
python train_ppo.py plain 1500000 && python train_ppo.py shielded 1500000
python run_eval.py && python mujoco_transfer.py 60 && python make_figs.py
python -c "import sys; sys.path.insert(0,'../tests'); import test_safety as t; t.test_shield_no_slip_no_overshoot_under_adversarial_actions()"
```
The test checks 200 adversarial episodes (random, full throttle, bang-bang) for zero slip and zero overshoot under the shield.
MIT licence.
