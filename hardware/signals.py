"""Replay hand and pose signals with the same local inputs as position.py."""
import csv
import io
import sys
from recordings import recordings, selected_trials
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs" / "hardware"
OUT.mkdir(parents=True, exist_ok=True)

def angle_degrees(obj, goal):
    obj_norm = np.linalg.norm(obj, axis=1)
    goal_norm = np.linalg.norm(goal, axis=1)
    for norms in (obj_norm, goal_norm):
        assert np.max(abs(norms - 1)) < 0.005
    a = obj / obj_norm[:, None]
    b = goal / goal_norm[:, None]
    dot = np.einsum("ij,ij->i", a, b)
    angle = np.degrees(2 * np.arccos(np.clip(abs(dot), 0, 1)))
    # Independent half-angle/chord identity also handles quaternion sign flips.
    chord = np.minimum(np.linalg.norm(a-b, axis=1), np.linalg.norm(a+b, axis=1))
    assert np.allclose(angle, np.degrees(4*np.arcsin(chord/2)), atol=0.00001)
    return angle

def landmark(t, gap, threshold):
    start = None
    for idx, d in enumerate(gap):
        if d > threshold:
            start = None
            continue
        if start is None:
            start = idx
        if t[idx] - t[start] >= .5:
            return idx
    return None

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def measure(log, trial, previous):
    t = np.asarray(log["time_array"], dtype=np.float64)
    t = t - t[0]
    obj, goal = [np.asarray(log[key+"_root_states_array"], dtype=np.float64) for key in ("object","goal")]
    joints, targets = [np.asarray(log[k], dtype=np.float64) for k in ("robot_joint_positions_array","robot_joint_pos_targets_array")]
    names = log["robot_joint_names"].tolist()
    hand = np.array([name.startswith("left_") for name in names])
    assert len(names) == len(set(names)) == 29 and hand.sum() == 22
    assert obj.shape == goal.shape == (len(t),13) and targets.shape == joints.shape == (len(t),29)
    assert all(np.isfinite(x).all() for x in (t,obj,goal,joints,targets))
    assert (np.diff(t)>0).all() and np.max(np.diff(t)) < .05 and t[-1]>=12
    gap = np.linalg.norm(obj[:,:3]-goal[:,:3], axis=1)
    angle = angle_degrees(obj[:,3:7],goal[:,3:7])
    rms = np.sqrt(np.mean((targets[:,hand]-joints[:,hand])**2, axis=1))
    result = {}
    for sec in [8,12]:
        i,j = np.searchsorted(t,[sec-3.9,sec],side="right")-1
        assert abs(gap[j] - float(previous[f"gap_{sec}"])) < 1e-12
        result[f"angle_{sec}"] = angle[j]
        result[f"angle_closure_{sec}"] = angle[i]-angle[j]
        result[f"hand_rms_{sec}"] = rms[j]
        # Causal hold of each observed value to the next sample; clip both ends.
        edges = np.r_[sec-3.9,t[i+1:j+1],sec]
        result[f"hand_mean_{sec}"] = np.dot(rms[i:j+1],np.diff(edges))/3.9
    for k in (4,5,6):
        i = landmark(t,gap,k/100)
        result[f"landmark_{k}"] = None if i is None else t[i]
        available = i is not None and t[-1]>=t[i]+3.9
        j = np.searchsorted(t,t[i]+3.9,side="right")-1 if available else None
        result[f"gap_{k}"] = gap[j] if available else None
        result[f"closure_{k}"] = gap[i]-gap[j] if available else None
    return dict(trial=trial, outcome=previous["outcome"], **result)

with (OUT/"CHECKPOINTS.csv").open() as f:
    reference = {int(row["trial"]):row for row in csv.DictReader(f)}
trials = selected_trials(sys.argv[2])
if {trial:outcome for trial, _, outcome in trials} != {k:r["outcome"] for k,r in reference.items()}:
    raise ValueError("Run position.py with this manifest first")
rows = []
with recordings(sys.argv[1]) as archive:
    for trial, name, outcome in trials:
        with np.load(io.BytesIO(archive.read(name)),allow_pickle=False) as log:
            rows.append(measure(log,trial,reference[trial]))
write_csv(OUT/"TRIALS.csv",rows)
ranks = []
for key in list(rows[0])[2:]:
    if key.startswith("landmark"):
        continue
    for fail in (r for r in rows if r["outcome"]=="failed"):
        successes = [r[key] for r in rows if r["outcome"]=="succeeded" and r[key] is not None]
        val = fail[key]
        higher = "closure" in key
        better = None if val is None else sum((s>val if higher else s<val) for s in successes)
        ties = None if val is None else sum(s==val for s in successes)
        ranks.append(dict(measure=key,failure=fail["trial"],value=val,successes=len(successes),
                          successes_better=better,ties=ties))
write_csv(OUT/"RANKS.csv",ranks)
