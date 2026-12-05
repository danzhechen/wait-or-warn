# Wait or Warn? Predicting Robot Task Completion from Execution History

This CS230 project asks whether watching a controller for the past 3.9 seconds improves a forecast of completion by 30 seconds. In the simulated Screw-Leg task, Current repeats the latest observation across 40 steps. History sees the 40 observations acquired at 10 Hz. Each uses a separately fitted single-layer GRU with 16 hidden units. Both observe the same final frame and elapsed time.

## Reproduce the results

From this directory, with Python 3.10 or newer, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

This CPU replay uses the included held predictions, complete attempt inventories, calibrated alert thresholds and PushT episode errors. It prints the following Screw-Leg probability comparison. Positive gain means Current's Brier error exceeds History's. Intervals resample layout families and keep the three training seeds together.

| Slow-progress panel | Forecasts / families | Current | History | Gain and paired 95% interval |
|---|---:|---:|---:|---:|
| Development, held layout families | 217 / 73 | 0.2041 | 0.1649 | +0.0392 [+0.0012, +0.0803] |
| Fresh pilot, exploratory | 50 / 22 | 0.0983 | 0.1212 | −0.0229 [−0.0632, +0.0142] |

History improved development forecasts during slow progress. The estimate went the other way on the fresh pilot, with uncertainty in both directions. The pilot included 63 complete layout pairs. Its original endpoint was false warnings on slow successes. Completion forecasting on those layouts was a secondary analysis after the pilot outcomes had been inspected.

## Run the observer

```sh
python -m pip install -r requirements-observer.txt
python observer.py --cohort development
python observer.py --cohort fresh
```

These commands normalize recorded simulation windows with the original training-fold scalers, load the 36 frozen parameter sets, and check the predicted probabilities against the archived values. To refit one model, run

```sh
python train.py --arm history --fold 0 --seed 7 --output outputs/history-f0-s7.npz
```

The fit uses the four training folds, archived sample weights and 320 full-batch Adam updates. Each layout family belongs to one of six folds. For a held fold numbered f, the next fold cyclically supplied calibration data. Parameter-level reproducibility across numerical libraries or machines can vary.

## From a forecast to a warning

A monitor alerts on its first strict crossing of the calibrated failure-risk cutoff. A timely warning must arrive by 12 seconds and at least two seconds before failure. Alerts were replayed offline and each attempt continued to its observed endpoint.

| Cohort and outcome | Current | History |
|---|---:|---:|
| Development timely failure recall | 30.98% | 39.69% |
| Development false warnings in slow-success families | 15.28% | 15.28% |
| Fresh pilot timely failure recall | 34.06% | 27.54% |
| Fresh pilot false warnings in slow-success families | 9.52% | 4.76% |

Development used the original eligible early schedule, including 4-second forecasts. Fresh warnings used 8 and 12 seconds. Rates give families equal weight and average three seeds. Failures without timely opportunity stay in the denominator. Only seven fresh families had a qualifying slow success. The early-warning tradeoff on new layouts remains unresolved.

## PushT and hardware

**PushT.** The observers were trained anew on 24 eligible fitting episodes. The repository contains episode-balanced errors for the 300 previously inspected evaluation episodes. With geometry and elapsed time, Current and History scored 0.33894 and 0.36055. With aligned prior commands, they scored 0.34680 and 0.34898. Commands narrowed History’s deficit. A time-only completion prior had the lowest error, 0.21832. The replay aggregates the matched episode errors. PushT training and untouched-episode validation are outside this release.

**Hardware.** The optional scripts compare changes in object pose and hand-joint tracking after successful insertion. Recording inputs and the trial-to-outcome mapping are supplied locally. See the [hardware instructions](hardware/README.md).

## Data and scope

[data/README.md](data/README.md) describes the observation windows, slow-progress flag, per-seed probabilities and evaluation units. Simulation windows and fitted weights are included for offline replay. Simulator assets, controller rollouts, lab recordings and infrastructure are outside this repository.
