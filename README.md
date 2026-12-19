# E38 wing optimization

Minimize full-wing drag at 10 m/s while producing at least 39.24 N of lift. The trainer uses a fully connected TD3 actor and twin critics. The saved wings and force tables come from earlier experiments.

## Setup

Run from this directory on Linux. The workstation uses Python 3.12, Gmsh 4.12.1, OpenCFD OpenFOAM v2412 and MPI. Install Gmsh, OpenFOAM and MPI separately. Adjust the OpenFOAM path for your installation.

```bash
source /usr/lib/openfoam/openfoam2412/etc/bashrc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The tests run on CPU and use a stand-in for CFD. To check the solver, evaluate a saved wing. This keeps the OpenFOAM case and writes `runs/check10548/result.json`.

```bash
python train.py evaluate check10548 --design TD3_10548 --speed 10 --ranks 4
```

A fresh four-rank run of this command gave 39.2831 N of lift and 4.2376 N of drag. It still met the lift target. The new drag was 0.49% above the archived result.

## Named runs

```bash
python train.py start wing01 --trials 20 --workers 4 --ranks 4
python train.py status wing01
python train.py resume wing01
python train.py resume wing01 --trials 20
```

- `start` reserves a new name. The defaults are one attempt, one worker and four MPI ranks per worker. The example runs up to four wings at once on 16 ranks.
- `status` reads the last checkpoint. Use a second terminal while training.
- Press Ctrl+C once to finish the current batch and save. Plain `resume` finishes the original budget. Adding `--trials 20` extends the target by 20 attempts. Use `--forever` on start or resume to run until stopped.
- A trial counts as an attempt even if it fails or is screened out. Only completed solves enter replay. Training pauses after six consecutive failures, checked at the end of a batch.

New runs initialize the networks randomly and start with fresh Adam optimizers and replay. Use `--seed` to set the random seed. Use `--weights runs/wing01/weights` to start a separate run from a compatible export. Older checkpoints with a different architecture cannot be resumed.

By default, training can start from TD3_10548, TD3_1324 or Trial_2272. Pass `--design TD3_1324` to start from that wing alone. The older s00265 section falls outside the current thickness constraint and is available through `evaluate` only.

## What gets saved

Keep the whole `runs/NAME/` folder to resume. Each batch saves the online and target networks, optimizer tensors, random states and pending proposals in `checkpoint.safetensors`. Replay is rebuilt from `trials/*.json`, which record the parent, geometry, applied action and outcome. Force histories are saved as CSV. Failed cases remain under `cases/` for inspection. A normal exit also exports the actor and both critics in `weights/`.

## Model and environment

`TD3.py` takes 155 inputs. The first 152 describe the wing, followed by lift, drag and score. The actor passes them through three `catlayer` layers of widths 250, 250 and 150. Each of its seven heads uses a `catlayer` and an `absSoft` output. Scalar heads use tanh.

| Action group | Hidden units | Outputs |
|---|---:|---:|
| Radius | 100 | 50 |
| Chord | 50 | 25 |
| Bend | 50 | 25 |
| Thickness | 50 | 25 |
| Local incidence | 50 | 25 |
| Global incidence | 5 | 1 |
| Projected half-span | 5 | 1 |

Each critic takes the 155 state values and all 152 applied action values, including span. Two 250-unit `catlayer` layers feed a scalar value estimate bounded by the remaining possible score improvement. Projected half-span ranges from 0.20 to 0.95 m and adjacent incidence changes are limited to 5°.

`environment.py` applies the constraints and calls `wing_mesher.py` and `wing_backend/`. Training screens out wings averaging under 34 N of lift over iterations 81–120, with a 10% bypass for audits. The solver checks force stability at 640 iterations and again at 1,280 if needed. Saved-wing evaluations skip the early screen.

`wing_score.py` computes the score. The reward is the change in score from the parent wing. `replay.py` selects parents and samples training batches. Each completed solve produces two critic updates and one actor update.

## Archived results

`data/designs.npz` holds the four full-scale wings, their reference forces and surface meshes. `data/profile.json` gives the section sampling points. The presentation snapshot in `data/seeds.csv.gz` and `data/trials.csv.gz` contains 7,696 seed records and 6,436 TD3 attempts. In the trials file, `index` uniquely identifies each attempt. Multiple attempts can share a training `step`.

The archived baseline used a different network and a shared pool of parent wings. Its lowest qualifying drag was **4.2171 N** at **39.2734 N** of lift for TD3 10548. These values describe the saved wing. Training the fully connected model here starts a new experiment.

The original exploratory notebook is in `notebooks/` and is optional for training.
