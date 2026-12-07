# Fatigue RL Agent

This project combines Python-generated job schedules, an AnyLogic simulation of fatigue in three operators, and a Deep Q-Network (DQN) that chooses whether to continue working, take a short recovery, or take a long recovery. Task order and operator assignments are fixed by the schedule; actual task durations and recovery decisions are determined during simulation.

## Project folders

| Path | Contents |
| --- | --- |
| `src/` | Schedule generation, dataset preparation, DQN training and inference, baselines, and results analysis. |
| `schedule/exploration/` | Merged schedule CSV used for exploration in AnyLogic mode 2. |
| `schedule/simulation/` | Evaluation schedule and offline GA recovery plan. |
| `data/anylogic_logs/` | Event and decision logs exported by AnyLogic for each seed. |
| `data/agent_log/` | Transition dataset used to train the DQN. |
| `models/` | Trained DQN checkpoint (`dqn_fatigue_agent.pth`). |
| `results/csv/` | KPI tables, per-seed indicators, and GA and training histories. |
| `rl_agent_multi_op.alp` | AnyLogic simulation model. |
| `thesis/` | Master's thesis (PDF) with the full description of the model, the state, the reward and the results. |

The AnyLogic model reads schedules from `schedule/` and writes its logs to `data/anylogic_logs/`. Both paths are relative to the project root. The batch scripts pass the root to the model in the environment variable `FATIGUE_RL_PROJECT_ROOT`. When the model is run by hand, the root is the folder from which AnyLogic runs it, normally the folder of the `.alp` file.

## Requirements

- Python 3.13 (tested) with the packages in `requirements.txt`: `pip install -r requirements.txt`.
- AnyLogic 8.9 for the simulation steps (the Personal Learning Edition is sufficient). The batch scripts run on Windows because they start `AnyLogic.exe` and use `tasklist` and `taskkill`. If AnyLogic is installed elsewhere than `C:\Program Files\AnyLogic 8.9 Personal Learning Edition\`, set the environment variable `ANYLOGIC_EXE` to its executable.
- Dataset building, training and analysis need only Python and run on any operating system.

## Reproducing the results from the published logs

The logs of all runs are included, so the dataset and the result tables can be recomputed without AnyLogic:

```
python src/analyze_experiments.py
python src/build_training_dataset.py
python src/train_from_transitions.py
```

`analyze_experiments.py` computes the KPI tables and figures from the logs in `data/anylogic_logs/` (50 seeds per policy) and writes the figures to `results/figures/`. Charts of a single run use seed 1 (`EXAMPLE_SEED` in the script). `build_training_dataset.py` rebuilds `data/agent_log/training_transitions.csv` from the exploration logs of seeds 1 to 10 and overwrites it. The rebuilt values equal the published ones up to floating-point rounding. `train_from_transitions.py` retrains the DQN from `data/agent_log/training_transitions.csv` and overwrites `models/dqn_fatigue_agent.pth`, so keep a copy of the published network if you want to compare the two.

## Python scripts

| File in `src/` | Purpose |
| --- | --- |
| `scheduling_generator.py` | Uses PyJobShop to create random schedules, AnyLogic-compatible CSV files, and Gantt charts; merges exploration schedules. |
| `run_exploration_batch.py` | Runs AnyLogic mode 2 for the requested seeds and collects exploration logs. |
| `anylogic_batch_runner.py` | Handles AnyLogic startup, timeouts, output checks, retries, and process cleanup. |
| `build_training_dataset.py` | Validates exploration logs, calculates the reward for each observed action, and builds transitions. |
| `rl_config.py` | Defines actions, fatigue thresholds, the 33 state features, normalization, and training settings. |
| `dqn_agent.py` | Implements the Q-network, replay memory, and DQN updates. |
| `train_from_transitions.py` | Trains the DQN and saves the checkpoint, loss history, and policy check. |
| `dqn_recovery_server.py` | Loads the trained model and sends actions to AnyLogic over TCP port 5005. |
| `generate_static_ga_baseline.py` | Optimizes a fixed recovery plan before simulation using a genetic algorithm. |
| `run_baseline_batch.py` | Prepares the GA plan and runs the three baselines for the selected seeds. |
| `analyze_experiments.py` | Produces KPI tables and figures from simulation logs. |

## Typical workflow

Run these commands from the project root in a Windows PowerShell terminal (`py` is the Windows Python launcher). Change `--count`, `--prefix`, and `--seeds` as needed. `--overwrite` replaces existing files with the same names. The published dataset uses exploration seeds 1 to 10, and the published evaluation uses seeds 1 to 50. The evaluation schedule `schedule/simulation/schedule_v1_01.csv` is included.

1. Generate schedules for exploration. `--count` is the number of schedules; `--merged-name` names the CSV that AnyLogic reads in mode 2. This command reproduces the 100 published exploration schedules.

   ```powershell
   py src/scheduling_generator.py --count 100 --seed 42 --prefix schedule_training --merged-name schedule_training_merged --output-set exploration --overwrite
   ```

2. Run exploration in AnyLogic mode 2 for the selected seeds. The batch script starts AnyLogic itself, so close any manually opened AnyLogic instance first.

   ```powershell
   py src/run_exploration_batch.py --seeds 1 2 3 4 5 --overwrite
   ```

3. Build the training dataset and train the agent.

   ```powershell
   py src/build_training_dataset.py
   py src/train_from_transitions.py
   ```

4. Run the three baselines in AnyLogic mode 1. The batch script also starts AnyLogic automatically.

   ```powershell
   py src/run_baseline_batch.py --seeds 1 2 3 4 5 --overwrite
   ```

5. Run the DQN-agent simulation manually as described below. After the simulations finish, generate the result tables and figures:

   ```powershell
   py src/analyze_experiments.py
   ```

## Running a simulation with the DQN agent

1. Open the project folder in VS Code. In its terminal, start the inference server:

   ```powershell
   py src/dqn_recovery_server.py
   ```

2. Wait for the terminal message `=== DQN SERVER LISTENING on 127.0.0.1:5005 ===`. Keep this terminal and the server running. If the model cannot be loaded, resolve the reported error before starting the experiment.
3. Open `rl_agent_multi_op.alp` in AnyLogic. You may launch AnyLogic while the server is starting, but do not run the agent experiment until the listening message appears.
4. In AnyLogic, set `experiment mode = 3` and run the **Simulation** experiment. AnyLogic sends each DQN decision state to the Python server and receives the selected action.
5. For a faster run, click **Virtual** in the AnyLogic simulation speed controls.

## License

The code, the data and the trained network in this repository are released under the MIT License (see `LICENSE`). The thesis in `thesis/` is not covered by this license.

## Citation

Tedesco, P. (2026). *Adaptive Recovery Control in Human-Centred Production Systems: A Deep Reinforcement Learning Framework for Fatigue-Aware Scheduling*. Master's thesis, University of Naples Federico II.
