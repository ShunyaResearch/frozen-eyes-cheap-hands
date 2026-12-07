"""The language experiments (Table 3), on LIBERO-Goal. Needs pipeline.py up to train_base (Goal features, wording states, Base controllers).

modal run agent/language.py::control       # is the instruction used? Base with / without the instruction, standard LIBERO (50 official states)
modal run agent/language.py::exp_b         # Qwen code / one-hot label / random vector, 2 seeds, official states 0-19
modal run agent/language.py::exp_f         # 90 frozen sentences: which picker maps new phrasings to the task (offline step)
modal run agent/language.py::exp_f_sim     # ... and the closed-loop runs (needs exp_b and exp_f)
modal run agent/language.py::exp_a_parse   # held-out compositions: Qwen splits each Goal instruction into skill, object, target
modal run agent/language.py::exp_a         # ... and trains and tests the three controllers with tasks 2 and 4 held out
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal  # noqa: E402

import controller as T  # noqa: E402
import sim as M  # noqa: E402

app = modal.App("frozen-agent-language")
vol = T.vol
OUT = Path("/vol/language")  # one folder per controller: norm.npz, pca/pca.npz, models/<tag>.pt
RES = T.DATA.parent / "results/run"
image = M.sim_image
GOAL = T.languages()[:10]
PARSE_PROMPT = ("Split this robot instruction into parts. Answer with JSON only, with keys \"skill\" (a short snake_case name for the kind of action), "
                "\"object\" (the thing the robot acts on, as written in the instruction) and \"target\" (where the object should end up, as written in the instruction, or null if there is none).\n"
                "Instruction: {}")


def save(name, r):
    RES.mkdir(parents=True, exist_ok=True); (RES / f"{name}.json").write_text(json.dumps(r, indent=1, default=float)); return r


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=3000, volumes={"/vol": vol}, max_containers=6)
def train(tag, cond, seed, holdout=(), quick=False, epochs=40):
    """C on LIBERO-Goal only. cond: qwen (codes z, random training wording each time) | onehot | random | split | split_id (exp_a).
    holdout: tasks removed from the demonstrations, the wordings and the PCA fit. Saves OUT/<tag>/ with norm.npz, pca/pca.npz, models/<tag>.pt."""
    import shutil

    import numpy as np
    import torch

    import goal as Lc

    torch.set_float32_matmul_precision("high")
    vol.reload()
    t0 = time.time()
    D = Lc.load(("libero_goal",), holdout=holdout)
    task = D["task"]
    if cond == "qwen":
        X = Lc.texts(exclude=holdout)
        codes = X["orig"]
        word = lambda i: X["words"][X["first"][task[i]] + (torch.rand(len(i), device="cuda") * X["count"][task[i]]).long()]
    elif cond in ("onehot", "random"):
        if cond == "onehot":
            codes = torch.zeros(20, 64, device="cuda"); codes[torch.arange(10), torch.arange(10)] = 1.0
            codes[10:20, 10:20] = torch.eye(10, device="cuda")  # unused (Long tasks), kept distinct
        elif cond == "random":
            g = torch.Generator().manual_seed(0)
            codes = torch.randn(20, 64, generator=g).to("cuda")
            ref = Lc.texts()["orig"][:10]
            codes = codes * (ref.norm(dim=1).mean() / codes[:10].norm(dim=1).mean())
        word = lambda i: codes[task[i]]
    told = lambda i: codes[task[i]]
    if cond in ("split", "split_id"):
        codes = torch.tensor(split_codes(cond, holdout), device="cuda")
        word = told = lambda i: codes[task[i]]
    import nets
    net = nets.make_split() if cond.startswith("split") else T.make_pi(64)
    net, err, secs = Lc.train_direct(D, told, word, epochs=1 if quick else epochs, seed=seed, net=net, log=tag)
    Q = OUT / tag
    (Q / "models").mkdir(parents=True, exist_ok=True); (Q / "pca").mkdir(exist_ok=True)
    torch.save(net.state_dict(), Q / f"models/{tag}.pt")
    shutil.copy("/vol/libero/pca/pca.npz", Q / "pca/pca.npz")
    np.savez(Q / "norm.npz", mu=D["mu"].cpu().numpy(), sd=D["sd"].cpu().numpy(), am=D["am"], asd=D["asd"], codes=codes.cpu().numpy())
    vol.commit()
    out = {"tag": tag, "cond": cond, "seed": seed, "holdout": list(holdout), "params": sum(p.numel() for p in net.parameters()), "held-out demo error": err, "seconds": time.time() - t0}
    print(out, flush=True)
    return out


def split_codes(cond, holdout):
    """Instruction table for split and split_id (20 rows, only the 10 Goal rows used): [skill one-hot | object vector | target vector].
    split: Qwen3-8B phrase states, centred on the training tasks' phrases and divided by one common scale.
    split_id: one learned vector per phrase (a one-hot), the same table shape. Skills and phrases come only from the training tasks;
    a skill or phrase that appears only in a held-out task gets zeros (never trained)."""
    import numpy as np

    import nets

    z = json.loads((OUT / "parses.json").read_text()); ph = np.load(OUT / "phrases.npz"); vec = dict(zip([str(x) for x in ph["phrase"]], ph["states"].astype(np.float64)))
    P = [z[str(t)] for t in range(10)]; trn = [t for t in range(10) if t not in holdout]
    skills = sorted({P[t]["skill"] for t in trn}); phrases = sorted({P[t][k] for t in trn for k in ("object", "target") if P[t][k]})
    assert len(skills) <= nets.NS and len(phrases) <= nets.DP
    mu = np.mean([vec[p] for p in phrases], 0); scale = np.sqrt(np.mean([(vec[p] - mu) ** 2 for p in phrases]))
    C = np.zeros((20, nets.NS + 2 * nets.DP), np.float32)
    for t in range(10):
        if P[t]["skill"] in skills: C[t, skills.index(P[t]["skill"])] = 1.0
        for k, off in (("object", nets.NS), ("target", nets.NS + nets.DP)):
            p = P[t][k]
            if not p: continue
            if cond == "split": C[t, off : off + nets.DP] = (vec[p] - mu) / scale
            elif p in phrases: C[t, off + phrases.index(p)] = 1.0
    return C


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def parse():
    """Qwen3-8B, prompted zero-shot (greedy, no examples, thinking off), splits each LIBERO-Goal instruction. Then the phrase states (qwen_states, layer L-3, last token, "\n" + phrase)."""
    import re

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import qwen_states as lt_states

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to("cuda").eval()
    out, raw = {}, {}
    for t, x in enumerate(GOAL):
        s = tok.apply_chat_template([{"role": "user", "content": PARSE_PROMPT.format(x)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(s, return_tensors="pt").to("cuda")
        with torch.no_grad(): g = m.generate(**ids, max_new_tokens=100, do_sample=False)
        raw[t] = tok.decode(g[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        j = json.loads(re.search(r"\{.*\}", raw[t], re.S).group(0))
        out[str(t)] = {"instruction": x, "skill": str(j["skill"]).strip().lower(), "object": (j.get("object") or "").strip().lower() or None, "target": (j.get("target") or "").strip().lower() or None}
        print(t, out[str(t)], flush=True)
    del m; torch.cuda.empty_cache()
    phrases = sorted({v[k] for v in out.values() for k in ("object", "target") if v[k]})
    S = lt_states.extract(phrases, batch=8)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parses.json").write_text(json.dumps(out, indent=1)); (OUT / "parses_raw.json").write_text(json.dumps(raw, indent=1))
    np.savez(OUT / "phrases.npz", phrase=np.array(phrases), states=S); vol.commit()
    return {"parses": out, "raw": raw, "phrases": phrases, "finite": bool(np.isfinite(S).all()), "seconds": time.time() - t0}


@app.function(image=image, gpu="A10G", cpu=16, memory=32768, timeout=3300, volumes={"/vol": vol}, max_containers=6)
def drive(cfg, jobs, workers=16):
    vol.reload()
    return M._drive(cfg, jobs, workers)


def goal_jobs(tids, trials, start=0):
    """LIBERO's official starting states start..start+trials-1 for each task."""
    return [{"suite": "libero_goal", "tid": t, "trial": k, "task": t, "dev": False, "replan": 10, "film": False} for t in tids for k in range(start, start + trials)]


def evaluate(tags, job_lists, kind="direct", kinds=None):
    kinds = kinds or [kind] * len(tags)
    args = [({"name": tag, "kind": k, "pi": tag, "root": str(OUT / tag), "check": False}, jobs)
            for tag, jobs, k in zip(tags, job_lists, kinds)]
    return list(drive.starmap(args, order_outputs=False))


def summarise(r):
    import numpy as np
    from math import sqrt

    rows = r["rows"]
    per = {}
    for t in sorted({x["tid"] for x in rows}):
        v = [x["success"] for x in rows if x["tid"] == t]
        per[t] = round(float(np.mean(v)), 3)
    v = [x["success"] for x in rows]
    n, p, z = len(v), float(np.mean(v)), 1.96
    c, w = (p + z * z / 2 / n) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return {"name": r["cfg"]["name"], "success": round(p, 3), "ci": [round(c - w, 3), round(c + w, 3)], "runs": n, "per_task": per, "seconds": round(r["seconds"])}


@app.local_entrypoint()
def control():
    """Base controllers (pipeline.py::train_base) on standard LIBERO, 50 official starting states per task; the no-instruction copy on LIBERO-Goal."""
    args = [({"name": f"base seed{s}", "kind": "direct", "pi": f"pi_long_last_{s}", "check": s == 0}, M.plan(["libero_goal", "libero_10"], 50, False, 10)) for s in range(3)]
    args.append(({"name": "base no instruction", "kind": "direct", "pi": "pi_long_last_blind_0", "blind": True}, M.plan(["libero_goal"], 50, False, 10)))
    res = []
    for r in drive.starmap(args, order_outputs=False):
        r.pop("film", None); M.show(r); res.append(r)
    save("control", res)


@app.local_entrypoint()
def exp_b(quick: bool = False):
    runs = [(f"b_{c}_{s}{'_quick' if quick else ''}", c, s) for c in ("qwen", "onehot", "random") for s in ((0,) if quick else (0, 1))]
    tr = list(train.starmap([(tag, c, s, (), quick) for tag, c, s in runs], order_outputs=False))
    jobs = goal_jobs([8], 2) if quick else goal_jobs(range(10), 20)
    ev = evaluate([x["tag"] for x in tr], [jobs] * len(tr))
    res = {"training": tr, "results": [summarise(r) for r in ev], "rows": {r["cfg"]["name"]: r["rows"] for r in ev}}  # rows: for paired intervals
    save(f"exp_b{'_quick' if quick else ''}", res)
    for s in sorted(res["results"], key=lambda x: x["name"]):
        print(s["name"], s["success"], s["ci"], s["per_task"])


@app.local_entrypoint()
def exp_a_parse():
    r = parse.remote()
    save("parses", r)
    for t, v in r["parses"].items(): print(t, v)
    print("phrases", r["phrases"], "finite", r["finite"])


@app.local_entrypoint()
def exp_a(quick: bool = False):
    """Qwen code, split-and-ground (Qwen phrases) and split-and-ground (labels), each with task 2 or task 4 held out, seeds 0 and 1.
    Held-out task: official states 0-49; the 9 trained tasks: states 0-19 each."""
    q = "_quick" if quick else ""
    runs = [(f"a_{c}_h{h}_{s}{q}", c, s, h) for h in (2, 4) for c in ("qwen", "split", "split_id") for s in ((0,) if quick else (0, 1))]
    if quick: runs = runs[:3]
    tr = list(train.starmap([(tag, c, s, (h,), quick) for tag, c, s, h in runs], order_outputs=False))
    info = {tag: (c, h) for tag, c, s, h in runs}
    jl = [goal_jobs([info[x["tag"]][1]], 2) + goal_jobs([0], 1) if quick else goal_jobs([info[x["tag"]][1]], 50) + goal_jobs([t for t in range(10) if t != info[x["tag"]][1]], 20) for x in tr]
    ev = evaluate([x["tag"] for x in tr], jl, kinds=["split" if info[x["tag"]][0].startswith("split") else "direct" for x in tr])
    res = []
    for r in ev:
        c, h = info[r["cfg"]["name"]]
        held = dict(r, rows=[x for x in r["rows"] if x["tid"] == h]); rest = dict(r, rows=[x for x in r["rows"] if x["tid"] != h])
        res.append({"name": r["cfg"]["name"], "cond": c, "held_out": h, "H": summarise(held), "trained9": summarise(rest)})
    save(f"exp_a{q}", {"training": tr, "results": res})
    for x in sorted(res, key=lambda x: x["name"]):
        print(x["name"], "H", x["H"]["success"], x["H"]["ci"], "| trained 9", x["trained9"]["success"], x["trained9"]["ci"])


CHOOSE_PROMPT = ("A robot can do exactly these 10 tasks:\n{tasks}\n"
                 "A person says: \"{x}\"\nWhich task does the person want? Answer with the task number only.")


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def pick(sentences, wordings):
    """Offline step. sentences: list of (true task, level, text). wordings: {task: [24 training wordings]} for the 10 Goal tasks.
    M1: the Qwen code inside the controller (its codes are saved for exp_f_sim). M3: MiniLM, nearest training wording. M4: word overlap.
    M2 (Qwen picks the task number) is choose_forced, below."""
    import re

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    import goal as Lc
    import qwen_states as lt_states
    t0 = time.time(); X = [x for _, _, x in sentences]; out = {}
    # M1: Qwen vector, same compression as the Experiment B Qwen controllers
    S = lt_states.extract([f"Robot task: {x}. The robot should" for x in X], batch=8)
    T_ = Lc.texts(); C = T_["code"](S).cpu().numpy(); O = T_["orig"][:10].cpu().numpy()
    out["M1"] = [int(np.argmin(((O - c) ** 2).sum(1))) for c in C]
    for s in (0, 1): np.savez(OUT / f"b_qwen_{s}/indirect_codes.npz", codes=C.astype(np.float32))
    vol.commit()
    # M3: MiniLM nearest training wording
    mt = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); mm = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to("cuda").eval()
    def emb(v):
        b = mt(v, padding=True, truncation=True, return_tensors="pt").to("cuda")
        with torch.no_grad(): h = mm(**b).last_hidden_state
        e = (h * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True); return torch.nn.functional.normalize(e, dim=-1)
    W = [(int(t), w) for t, ws in wordings.items() for w in ws]; E = emb([w for _, w in W]); Q = emb(X)
    out["M3"] = [W[i][0] for i in (Q @ E.T).argmax(1).tolist()]
    # M4: word overlap
    words = lambda s: set(re.findall(r"[a-z']+", s.lower()))
    def overlap(x):
        sc = [(len(words(x) & words(w)) / len(words(x) | words(w)), -t) for t, w in W]; return -max(sc)[1]
    out["M4"] = [overlap(x) for x in X]
    out["seconds"] = time.time() - t0
    return out


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def choose_forced(texts, prefix=""):
    """M2: Qwen3-8B picks the task number: the most probable of "0".."9" after the answer is started for it (prefix)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time(); tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to("cuda").eval()
    digits = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]; tasks = "\n".join(f"{i}. {s}" for i, s in enumerate(GOAL)); out, prob = [], []
    for x in texts:
        s = tok.apply_chat_template([{"role": "user", "content": CHOOSE_PROMPT.format(tasks=tasks, x=x)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix
        ids = tok(s, return_tensors="pt").to("cuda")
        with torch.no_grad(): lg = m(**ids).logits[0, -1].float()
        p = torch.softmax(lg, -1)[digits]; out.append(int(p.argmax())); prob.append(round(float(p.sum()), 3))
    return {"M2": out, "digit_mass": prob, "seconds": time.time() - t0}


@app.local_entrypoint()
def exp_f():
    import hashlib

    f = T.DATA / "indirect_sentences.json"; h = hashlib.sha256(f.read_bytes()).hexdigest()
    assert h == "6e59a48d0dfbfa53f46d0f2d832a09f475b3450e16ccaaebae20f5bcd45e948e", "test sentences changed"
    S = json.loads(f.read_text()); sent = [(int(t), lv, x) for t, d in S.items() for lv, v in d.items() for x in v]
    TW = json.loads((T.DATA / "train_wordings.json").read_text()); W = {i: TW[GOAL[i]] for i in range(10)}
    a, b = pick.spawn(sent, W), choose_forced.spawn([x for _, _, x in sent], "The person wants task number ")
    r, c = a.get(), b.get(); r["M2"], r["M2_digit_mass"] = c["M2"], c["digit_mass"]
    save("exp_f_offline", {"sentences": sent, **r})
    for mth in ("M1", "M2", "M3", "M4"):
        acc = {lv: round(sum(p == t for p, (t, l, _) in zip(r[mth], sent) if l == lv) / 30, 3) for lv in ("reworded", "indirect", "goal")}
        print(mth, acc)


@app.local_entrypoint()
def exp_f_sim():
    z = json.loads((RES / "exp_f_offline.json").read_text()); sent = z["sentences"]; states = range(3)
    args = []
    for s in (0, 1):
        args.append(({"name": f"f_M1_{s}", "kind": "direct", "pi": f"b_qwen_{s}", "root": str(OUT / f"b_qwen_{s}"), "codes_file": "indirect_codes.npz", "check": False},
                     [{"suite": "libero_goal", "tid": t, "trial": k, "task": i, "dev": False, "replan": 10, "film": False} for i, (t, _, _) in enumerate(sent) for k in states]))
        need = sorted({(t, p, k) for mth in ("M2", "M3", "M4") for p, (t, _, _) in zip(z[mth], sent) if p >= 0 for k in states})
        args.append(({"name": f"f_pick_{s}", "kind": "direct", "pi": f"b_onehot_{s}", "root": str(OUT / f"b_onehot_{s}"), "check": False},
                     [{"suite": "libero_goal", "tid": t, "trial": k, "task": p, "dev": False, "replan": 10, "film": False} for t, p, k in need]))
    print("runs", [len(j) for _, j in args])
    ev = list(drive.starmap(args, order_outputs=False))
    R = {r["cfg"]["name"]: r["rows"] for r in ev}
    res = {}
    for s in (0, 1):
        m1 = {(x["task"], x["trial"]): x["success"] for x in R[f"f_M1_{s}"]}
        sh = {(x["tid"], x["task"], x["trial"]): x["success"] for x in R[f"f_pick_{s}"]}
        res[f"M1_{s}"] = [[bool(m1[(i, k)]) for k in states] for i in range(len(sent))]
        for mth in ("M2", "M3", "M4"):
            res[f"{mth}_{s}"] = [[bool(sh[(t, p, k)]) if p >= 0 else False for k in states] for p, (t, _, _) in zip(z[mth], sent)]
    save("exp_f_sim", {"sentences": sent, "success": res})
    for mth in ("M1", "M2", "M3", "M4"):
        line = {}
        for lv in ("reworded", "indirect", "goal"):
            v = [x for s in (0, 1) for (t, l, _), r in zip(sent, res[f"{mth}_{s}"]) if l == lv for x in r]; line[lv] = round(sum(v) / len(v), 3)
        print(mth, line)
