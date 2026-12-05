"""Draw the hardware follow-up figure from its per-trial results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[1] / "outputs" / "hardware"
out.mkdir(parents=True, exist_ok=True)
with (out/"TRIALS.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.35), sharey=True)
fig.subplots_adjust(left=.09,right=.98,bottom=.20,top=.76,wspace=.25)
panels = [
    ("angle_12","Goal orientation gap","Degrees at 12 s"),
    ("hand_mean_12","Hand tracking error","Mean RMS error, 8.1–12 s\n(logged joint units)"),
    ("gap_5","Position gap after approach","3.9 s after near-goal landmark\n(logged position units)"),
]
for ax,(key,title,xlabel) in zip(axes,panels):
    for i,row in enumerate(rows):
        if not row[key]:
            continue
        fail = row["outcome"] == "failed"
        ax.scatter(float(row[key]),i,s=64 if fail else 42,marker="D" if fail else "o",
                   color="#b44324" if fail else "#266f78", zorder=3)
    ax.set_xlim(left=0)
    ax.set_title(title,fontsize=11,loc="left",pad=9)
    ax.set_xlabel(xlabel,fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=".87",linewidth=.6)
    ax.spines[["right","top","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].set_yticks(range(len(rows)),labels=["Trial "+r["trial"] for r in rows])
axes[0].set_ylim(len(rows)-.6,-.45)
fig.text(.09,.94,"Hardware measurements in trials with successful insertion",fontsize=15,weight="bold")
fig.text(.09,.86,"Circles: screw succeeded     Diamonds: screw failed",fontsize=10)
fig.savefig(out/"HARDWARE-COMPARISON.png",dpi=180)
