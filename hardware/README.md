# Hardware replay

Use a local ZIP of NPZ recordings and a private CSV manifest containing three columns: `trial` (numeric ID), `member` (exact NPZ entry in the recording ZIP), and `outcome` (`succeeded` or `failed`). Select trials with successful insertion and record the subsequent screw outcome. The scripts also accept an outer archive containing the recording ZIP. Supply recordings with the same logged joint and pose schema and at least 12 seconds of observations.

From the repository root, run

```sh
python -m pip install -r requirements-hardware.txt
python hardware/position.py local-data/recordings.zip local-data/labels.csv
python hardware/signals.py local-data/recordings.zip local-data/labels.csv
python hardware/figure.py
```

Outputs go to `outputs/hardware/`. The two recording-time checkpoints are 8 and 12 seconds. The pose and hand-tracking history spans the preceding 3.9 seconds. A second analysis aligns trials on the first 0.5 seconds continuously within 0.05 logged position units of the goal, with checks at 0.04 and 0.06. This landmark measures proximity; physical insertion and failure times require separate labels.
