"""The locked test (data/final_subset.json): fresh LIBERO-Plus variants, disjoint from the 700-variant development set.
Usage: python -I sampling/sample_final.py <LIBERO-plus checkout> data/languages.json data/dev_subset.json <out.json>
100 variants per perturbation axis per suite (Goal, Long): up to 10 per original task, topped up to 100 from the same axis, random.Random(1)."""
import collections, json, os, re, sys
import random

repo, lang_file, dev_file, out = sys.argv[1:5]
L = json.load(open(lang_file))
C = json.load(open(f"{repo}/libero/libero/benchmark/task_classification.json"))
dev = {(v["suite"], v["name"]) for v in json.load(open(dev_file))["variants"]}
SUITES, OFFSET, PER_TASK = ("libero_goal", "libero_10"), {"libero_goal": 0, "libero_10": 10}, 10
AXES = ["Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout"]
ROOT = f"{repo}/libero/libero"


def base(name):
    s = name.split("_view_")[0]
    s = re.sub(r"(_moved)?_level\d+_sample\d+$", "", s)
    s = re.sub(r"_(language|table|tb|light|add)_\d+$", "", s)
    s = re.sub(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", s)
    return s.replace("_", " ")


def init_file(folder, name):  # same rule as agent/plus_sim.init_file
    f = name
    if "_language_" in f: f = f.split("_language_")[0]
    elif "_view_" in f: f = f.split("_view_")[0]
    else:
        f = re.sub(r"_table_\d+", "", f); f = re.sub(r"_tb_\d+", "", f); f = f.split("_light_")[0]
    single = "_add_" in name or "_level" in name
    return os.path.join(ROOT, "init_files", *(("libero_newobj",) if single else ()), folder, f + ".pruned_init")


rng, picked, report = random.Random(1), [], {}
for suite in SUITES:
    rows = [r for r in C[suite] if (suite, r["name"]) not in dev]
    for r in rows:
        r["task"] = L.index(base(r["name"])); assert OFFSET[suite] <= r["task"] < OFFSET[suite] + 10
    for axis in AXES:
        cell = collections.defaultdict(list)
        for r in rows:
            if r["category"] == axis: cell[r["task"]].append(r)
        tasks_left = len(cell)  # a task can have no unused variants left on an axis; the top-up covers it
        take, left = [], []
        for t in sorted(cell):
            v = sorted(cell[t], key=lambda r: r["id"])
            k = set(rng.sample(range(len(v)), min(PER_TASK, len(v))))
            take += [v[i] for i in sorted(k)]; left += [v[i] for i in range(len(v)) if i not in k]
        take += rng.sample(left, 10 * PER_TASK - len(take))
        for r in take:
            picked.append({"suite": suite, "id": r["id"], "name": r["name"], "axis": axis, "difficulty": r["difficulty_level"], "task": r["task"]})
        report[f"{suite} | {axis}"] = {"available": sum(len(x) for x in cell.values()), "tasks_with_unused_variants": tasks_left, "picked": len(take)}
bad = [p["name"] for p in picked if not os.path.exists(f"{ROOT}/bddl_files/{p['suite']}/{p['name'].split('_view_')[0]}.bddl") or not os.path.exists(init_file(p["suite"], p["name"]))]
assert not bad, bad[:5]
assert not ({(p["suite"], p["name"]) for p in picked} & dev)
json.dump({"seed": 1, "per_task_per_axis": PER_TASK, "variants": picked, "report": report}, open(out, "w"), indent=1)
print(len(picked), "variants, all scene and start files present, none in the development set")
for k, v in report.items(): print(k, v)
