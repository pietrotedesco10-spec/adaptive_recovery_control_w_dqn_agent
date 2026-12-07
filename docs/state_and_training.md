# State, exploration policy and training settings

This page lists the inputs and settings of the DQN controller. The values are those in `src/rl_config.py`, `src/dqn_agent.py` and the AnyLogic model `rl_agent_multi_op.alp`.

## Actions and thresholds

At each decision the controller chooses among three actions: `0` continue working, `1` short recovery, `2` long recovery. The fatigue thresholds are H_x = 0.40 and H_y = 0.80 (`HX`, `HY` in `src/rl_config.py`).

## State: 33 features in four groups

The order below is the order of `STATE_COLUMNS` in `src/rl_config.py`, which is also the order sent by AnyLogic over TCP. `normalize_state_values` scales every feature before it enters the network.

| No. | Feature | Group | Meaning |
| ---: | --- | --- | --- |
| 1 | `operatorType` | Operator condition | Which operator (A, B or C) |
| 2 | `numberLongRecoveries` | Operator condition | Long recoveries taken so far |
| 3 | `numberAdaptiveRecoveries` | Operator condition | Short recoveries taken so far |
| 4 | `timeSinceLastRecovery` | Operator condition | Time since the last recovery |
| 5 | `currentFatigue` | Operator condition | Current fatigue F |
| 6 | `timeToReachHy` | Operator condition | Estimated time until F reaches H_y under continued work |
| 7 | `lastServiceTime` | Operator condition | Most recent service time computed by the model |
| 8 | `otherOperatorOnBreak` | Multi-operator state | Whether another operator is on a recovery |
| 9 | `numberOperatorsOnBreak` | Multi-operator state | Number of operators on a recovery |
| 10 | `workTime` | Operator condition | Cumulative work time |
| 11 | `tdNormCumsumCurrentShift` | Operator condition | Cumulative normalised processing effort since the last recovery or shift reset |
| 12 | `lastJobHadBreak` | Operator condition | Whether the last job included a recovery |
| 13 | `fatigueA` | Multi-operator state | Fatigue of operator A |
| 14 | `fatigueB` | Multi-operator state | Fatigue of operator B |
| 15 | `fatigueC` | Multi-operator state | Fatigue of operator C |
| 16 | `operatorAOnBreak` | Multi-operator state | Operator A is in, or has requested, a recovery |
| 17 | `operatorBOnBreak` | Multi-operator state | Operator B is in, or has requested, a recovery |
| 18 | `operatorCOnBreak` | Multi-operator state | Operator C is in, or has requested, a recovery |
| 19 | `numberOperatorsWorking` | Multi-operator state | Number of operators working |
| 20 | `globalAverageFatigue` | Multi-operator state | Mean fatigue of the three operators |
| 21 | `globalMaxFatigue` | Multi-operator state | Highest fatigue of the three operators |
| 22 | `globalMinFatigue` | Multi-operator state | Lowest fatigue of the three operators |
| 23 | `fatigueImbalance` | Multi-operator state | Highest minus lowest fatigue of the three operators |
| 24 | `nextTaskType` | Next-task anticipation | 1 if the next scheduled activity is a task, 0 if it is an idle period |
| 25 | `nextTaskDuration` | Next-task anticipation | Planned duration of the next activity |
| 26 | `predictedFatigueAfterNextTask` | Next-task anticipation | Forecast fatigue after the next activity |
| 27 | `secondTaskType` | Next-task anticipation | 1 if the activity after the next one is a task, 0 if it is an idle period |
| 28 | `predictedFatigueAfterTwoTasks` | Next-task anticipation | Forecast fatigue after the next two activities |
| 29 | `timeToNextIdle` | Schedule context | Planned time until the operator's next idle period |
| 30 | `nextIdleDuration` | Schedule context | Planned duration of that idle period |
| 31 | `remainingScheduledDuration` | Schedule context | Planned remaining time of the operator's schedule |
| 32 | `secondTaskDuration` | Next-task anticipation | Planned duration of the activity after the next one |
| 33 | `nextTaskReady` | Next-task anticipation | Whether precedence allows the next task to start |

Group sizes: operator condition 10, multi-operator state 13, next-task anticipation 7, schedule context 3.

## Exploration policy (AnyLogic mode 2)

The training data come from exploration runs in which `selectExplorationAction` in the AnyLogic model draws the action at random, with probabilities that depend on the operator's fatigue F:

| Fatigue | Continue | Short recovery | Long recovery |
| --- | :---: | :---: | :---: |
| F < H_x | 1 | 0 | 0 |
| H_x ≤ F < 0.70 | 1/3 | 1/3 | 1/3 |
| 0.70 ≤ F < H_y | 0.20 | 0.40 | 0.40 |
| F ≥ H_y | 0.10 | 0.20 | 0.70 |

The published dataset `data/agent_log/training_transitions.csv` comes from exploration seeds 1 to 10 on the 100 training schedules in `schedule/exploration/`.

## Training settings (`src/train_from_transitions.py`)

| Setting | Value |
| --- | --- |
| Network | Two hidden layers of 64 ReLU units |
| Loss | Smooth L1 (Huber) loss |
| Optimiser | Adam, learning rate 0.00025 |
| Discount factor | 0.95 |
| Gradient steps | 30,000 |
| Minibatch size | 128 |
| Target network | Copied from the online network every 500 steps; the target uses the maximum Q-value of the target network |
| Gradient clipping | Maximum norm 5 |
| Random seed | 42 |
