"""Replay two recording landmarks using a local archive and outcome manifest."""
import csv
import io
import sys
from recordings import recordings, selected_trials
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "outputs" / "hardware"
out.mkdir(parents=True, exist_ok=True)
trials = selected_trials(sys.argv[2])
fig, axes = plt.subplots(len(trials), 2, squeeze=False, figsize=(9, 1.7 * len(trials)),
                         sharex=True, sharey=True, layout="constrained")
records = []
with recordings(sys.argv[1]) as archive:
    for trial, name, outcome in trials:
        with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as log:
            t = log["time_array"].astype(float)
            t -= t[0]
            obj, goal = [np.asarray(log[key+"_root_states_array"][:, :3], dtype=np.float64) for key in ("object","goal")]
        assert obj.shape == goal.shape == (len(t), 3)
        assert all(np.isfinite(a).all() for a in (t,obj,goal)) and (np.diff(t)>0).all() and t[-1]>=12
        gap = np.linalg.norm(obj-goal,axis=1)
        row = dict(trial=trial,outcome=outcome)
        for checkpoint in (8,12):
            start,end = np.searchsorted(t,[checkpoint-3.9,checkpoint],side="right")-1
            closure = gap[start]-gap[end]
            denominator = gap[start] + gap[end]
            direction = (((obj-goal)[start]+(obj-goal)[end])/denominator
                         if denominator else np.zeros(3))
            oc = (obj[start]-obj[end]) @ direction
            gc = (goal[end]-goal[start]) @ direction
            assert abs(closure-oc-gc)<1e-12
            for key,value in dict(start=t[start],end=t[end],gap=gap[end],closure=closure,
                                  object_contribution=oc,goal_contribution=gc).items():
                row[f"{key}_{checkpoint}"]=value
        for col,xyz in enumerate((obj,goal)):
            ax = axes[len(records),col]
            sel=t<=12
            ax.plot(t[sel],(xyz-xyz[0])[sel],lw=1)
            for x in (8,12): ax.axvline(x,color="#707070",ls=":",lw=.8)
            ax.axhline(0,color="gray",lw=.4)
            if col==0: ax.set_ylabel(f"Trial {trial}\n{outcome}")
        records.append(row)
for r in records:
    for t in (8,12):
        for key,cmp in (("gap",np.less),("closure",np.greater)):
            if r["outcome"]=="failed":
                vals=[s[f"{key}_{t}"] for s in records if s["outcome"]=="succeeded"]
                r[f"successes_better_{key}_{t}"]=sum(cmp(vals,r[f"{key}_{t}"]))
                r[f"ties_{key}_{t}"]=sum(np.equal(vals,r[f"{key}_{t}"]))
with (out/"CHECKPOINTS.csv").open("w") as stream:
    w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
    w.writeheader()
    w.writerows(records)
for ax,title in zip(axes[0],("Object position","Logged goal position")): ax.set_title(title)
axes[0,1].legend(axes[0,1].lines[:3],["x","y","z"],loc="best",ncol=3)
fig.suptitle("Position change from recording start · logged units")
fig.supxlabel("Seconds from recording start")
axes[-1,0].set_xlim(0,12.1)
fig.savefig(out/"OBJECT-AND-GOAL.png",dpi=160)
