"""The development set (data/dev_subset.json): a fixed, stratified LIBERO-Plus subset, used to choose settings before the locked test.
Usage: python -I sampling/sample_dev.py <LIBERO-plus checkout> data/languages.json <out.json>
50 variants per perturbation axis per suite (Goal, Long): up to 5 per original task, topped up to 50 from the
same axis if a task has fewer, drawn with Python random.Random(0)."""
import collections, json, re, sys
import random

repo, lang_file, out = sys.argv[1:4]
L = json.load(open(lang_file))
C = json.load(open(f"{repo}/libero/libero/benchmark/task_classification.json"))
SUITES, OFFSET, PER_TASK = ("libero_goal", "libero_10"), {"libero_goal": 0, "libero_10": 10}, 5
AXES = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]


def base(name):
    """The original LIBERO task a variant was made from."""
    s = name.split("_view_")[0]
    s = re.sub(r"(_moved)?_level\d+_sample\d+$", "", s)
    s = re.sub(r"_(language|table|tb|light|add)_\d+$", "", s)
    s = re.sub(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", s)
    return s.replace("_", " ")


rng, picked, report = random.Random(0), [], {}
for suite in SUITES:
    rows = C[suite]
    for r in rows:
        t = L.index(base(r["name"]))
        assert OFFSET[suite] <= t < OFFSET[suite] + 10, r["name"]
        r["task"] = t
    for axis in AXES:
        cell = collections.defaultdict(list)
        for r in rows:
            if r["category"] == axis: cell[r["task"]].append(r)
        assert len(cell) == 10, (suite, axis, len(cell))
        take, left = [], []
        for t in sorted(cell):  # up to 5 per task; a task with fewer gives all it has
            v = sorted(cell[t], key=lambda r: r["id"])
            k = set(rng.sample(range(len(v)), min(PER_TASK, len(v))))
            take += [v[i] for i in sorted(k)]; left += [v[i] for i in range(len(v)) if i not in k]
        take += rng.sample(left, 10 * PER_TASK - len(take))  # top up to 50 from the axis's other variants
        for r in take:
            picked.append({"suite": suite, "id": r["id"], "name": r["name"], "axis": axis, "difficulty": r["difficulty_level"], "task": r["task"]})
        full = collections.Counter(r["difficulty_level"] for r in rows if r["category"] == axis)
        sub = collections.Counter(p["difficulty"] for p in picked if p["suite"] == suite and p["axis"] == axis)
        report[f"{suite} | {axis}"] = {"full": sum(full.values()), "full_difficulty": {str(k): v for k, v in sorted(full.items(), key=str)}, "subset_difficulty": {str(k): v for k, v in sorted(sub.items(), key=str)}}
json.dump({"seed": 0, "per_task_per_axis": PER_TASK, "variants": picked, "difficulty_check": report}, open(out, "w"), indent=1)
print(len(picked), "variants")
for k, v in report.items(): print(k, v)
