"""Local manifest for the labeled recordings selected for comparison."""
import csv
import io
from contextlib import contextmanager
from pathlib import Path
import zipfile


def selected_trials(manifest):
    with Path(manifest).open(newline="") as source:
        rows = list(csv.DictReader(source))
    trials = []
    seen_ids, seen_members = set(), set()
    for row in rows:
        trial, member, outcome = int(row["trial"]), row["member"], row["outcome"]
        if trial in seen_ids or member in seen_members or not member.endswith(".npz"):
            raise ValueError("Use distinct trial IDs and distinct NPZ member paths")
        if outcome not in {"failed", "succeeded"}:
            raise ValueError("Use failed or succeeded for the screw outcome")
        trials.append((trial, member, outcome))
        seen_ids.add(trial)
        seen_members.add(member)
    if {v[2] for v in trials} != {"failed", "succeeded"}:
        raise ValueError("Select insertion successes with both screw outcomes")
    return trials


@contextmanager
def recordings(path):
    with zipfile.ZipFile(path) as outer:
        if any(n.endswith(".npz") for n in outer.namelist()):
            yield outer
        else:
            nested = [n for n in outer.namelist() if n.endswith(".zip")]
            if len(nested) != 1:
                raise ValueError("Provide a ZIP of recordings or one containing a single recording ZIP")
            with zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) as inner:
                yield inner
