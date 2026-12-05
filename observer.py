"""Run either frozen Screw-Leg observer on the included 40-step simulation windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parent / "data" / "screw_leg"


class CompletionObserver(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(176, 16, batch_first=True)
        self.last_head = nn.Linear(16, 1)

    def forward(self, windows):
        _, hidden = self.gru(windows)
        return self.last_head(hidden[-1]).squeeze(-1)


def inputs(windows, settings, arm):
    mean = np.array(settings["mean"], dtype=np.float32)
    std = np.array(settings["std"], dtype=np.float32)
    windows = np.clip((windows - mean) / std, -10, 10)
    if arm == "current":
        windows = np.repeat(windows[:, -1:], 40, axis=1)
    return torch.from_numpy(windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["development", "fresh"], default="fresh")
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = json.loads((DATA / "folds.json").read_text())
    with np.load(DATA / f"{args.cohort}_windows.npz") as source:
        windows = source["X"]
    with np.load(DATA / f"{args.cohort}.npz") as panel, np.load(DATA / "weights.npz") as weights:
        model = CompletionObserver().eval()
        for arm in ("current", "history"):
            scores = np.empty_like(panel[arm])
            for fold in np.unique(panel["fold"]):
                mask = panel["fold"] == fold
                x = inputs(windows[mask], settings[str(fold)], arm)
                for i, seed in enumerate((7, 8, 9)):
                    prefix = f"{arm}_{fold}_{seed}_"
                    state = {k:torch.from_numpy(weights[prefix + k]) for k in model.state_dict()}
                    model.load_state_dict(state)
                    with torch.inference_mode():
                        scores[i, mask] = model(x).sigmoid().numpy()
            err = np.max(np.abs(scores - panel[arm]))
            if not np.allclose(scores, panel[arm], atol=2e-5, rtol=0):
                raise ValueError(f"{arm} prediction mismatch: maximum error {err}")
            print(f"{args.cohort} {arm}: matched {scores.size} predictions; maximum error {err:.3g}")


if __name__ == "__main__":
    main()
