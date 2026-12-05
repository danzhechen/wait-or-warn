# Wait or Warn?

Can recent execution history tell whether a slow robot assembly attempt will still finish? On simulated Screw-Leg, **Current** sees the latest observation and **History** sees the same observation plus the preceding 3.9 seconds. Both use a single-layer, 16-unit GRU to predict completion by 30 seconds.

## Reproduce the main results

From the repository root, with Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

The CPU replay uses included data. During slow progress on held-out development layouts, History reduced Brier error from **0.2041 to 0.1649**. On the smaller fresh pilot, Current scored **0.0983** and History **0.1212**. The paired interval there allowed either observer to win. The pilot was designed to measure false warnings. Only seven fresh families had a slow attempt that ultimately succeeded.

| Report section | What you can reproduce here |
|---|---|
| 4 and 5.1 · Screw-Leg forecasts | [replay.py](replay.py) scores saved predictions. [observer.py](observer.py) checks frozen models against those predictions. [train.py](train.py) refits one model. |
| 5.2 · Early warnings | The same replay counts failures flagged by 12 seconds with at least two seconds of lead, and families in which a slow success drew an alert. The separate one-second paired examples are reported in the paper. |
| 5.1 · PushT | The replay averages [saved episode errors](data/pusht/episode_errors.csv) across 300 previously inspected episodes for the clock, geometry and command comparisons. |
| 5.3 · Lab trials | [Hardware scripts](hardware/README.md) compute the position and joint-tracking measures. They require your own authorized recordings and outcome manifest. |

## Run the Screw-Leg observers

```sh
python -m pip install -r requirements-observer.txt
python observer.py --cohort development
python observer.py --cohort fresh
python train.py --arm history --fold 0 --seed 7 --output outputs/history-f0-s7.npz
```

The inference commands check all 36 frozen observer fits. The last command refits one History observer using four training folds and 320 full-batch Adam updates.

[Data descriptions and upstream attribution](data/README.md)
