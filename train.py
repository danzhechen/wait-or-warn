"""Fit a single matched Screw-Leg monitor with the original fold recipe."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from observer import DATA, CompletionObserver, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["current", "history"], required=True)
    parser.add_argument("--fold", type=int, choices=range(6), required=True)
    parser.add_argument("--seed", type=int, choices=[7, 8, 9], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads((DATA / "folds.json").read_text())[str(args.fold)]
    idx = np.array(settings["training_indices"])
    with np.load(DATA / "development_windows.npz") as source:
        x = inputs(source["X"][idx], settings, args.arm)
    with np.load(DATA / "development.npz") as panel:
        fold = panel["fold"]
        permitted = (fold != args.fold) & (fold != (args.fold + 1) % 6)
        if not np.array_equal(idx, np.flatnonzero(permitted)):
            raise ValueError("Training indices do not match the held/calibration split")
        y = torch.from_numpy(panel["label"][idx].astype(np.float32))
    weights = torch.tensor(settings["weights"], dtype=torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = CompletionObserver()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    for _ in range(320):
        optimizer.zero_grad(set_to_none=True)
        loss = (weights * F.binary_cross_entropy_with_logits(model(x), y, reduction="none")).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    print(f"Saved {args.arm}, fold {args.fold}, seed {args.seed} to {args.output}")


if __name__ == "__main__":
    main()
