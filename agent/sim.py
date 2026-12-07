"""The LIBERO simulator on Modal: images, the simulator worker, and the driver that runs C in closed loop.

A run: 10 waiting steps, then C is called every 10 actions on the 2-picture clip (the older picture is taken 3 actions
before the call); it fails after 300 (Goal) or 520 (Long) actions, as in OpenVLA's evaluation.
"""
import os
import time
from pathlib import Path

import modal

import controller as T

vol, R = T.vol, T.R
LIBERO = ("https://github.com/Lifelong-Robot-Learning/LIBERO.git", "8f1084e3132a39270c3a13ebe37270a43ece2a01")
LIBERO_PLUS = ("https://github.com/sylvestf/LIBERO-plus.git", "4976dc30028e805ff8094b55501d532c48fec182")
APT = ("git", "libegl1", "libgl1", "libgles2", "libglvnd0", "libosmesa6", "libglib2.0-0", "ffmpeg")
PIP = ("torch==2.10.0", "torchvision==0.25.0", "transformers==5.15.1", "numpy==1.24.4", "robosuite==1.4.0", "mujoco==2.3.7", "bddl==1.0.1", "easydict", "future", "gym==0.25.2", "cloudpickle", "einops",
       "opencv-python-headless<4.11", "imageio[ffmpeg]", "matplotlib", "pyyaml", "h5py", "scipy", "pillow", "numba", "termcolor", "accelerate")
ENV = {"HF_HOME": "/vol/hf", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "LIBERO_CONFIG_PATH": "/root/.libero", "NVIDIA_DRIVER_CAPABILITIES": "all"}


def _config(root):
    return (f"mkdir -p /root/.libero && printf 'benchmark_root: {root}/libero/libero\\nbddl_files: {root}/libero/libero/bddl_files\\n"
            f"init_states: {root}/libero/libero/init_files\\ndatasets: /tmp\\nassets: {root}/libero/libero/assets\\n' > /root/.libero/config.yaml")


def _clone(url, commit, root):
    return f"git clone {url} {root} && git -C {root} checkout {commit}"


def _local(image):
    return (image.add_local_file(str(T.DATA / "languages.json"), "/root/languages.json")
            .add_local_file(str(T.DATA / "train_wordings.json"), "/root/train_wordings.json").add_local_python_source(*T.SRC))


# original LIBERO: standard tests and rendering the training pictures
sim_image = _local(modal.Image.debian_slim(python_version="3.10").apt_install(*APT).pip_install(*PIP).env({**ENV, "PYTHONPATH": "/root/LIBERO"})
                   .run_commands(_clone(*LIBERO, "/root/LIBERO"), _config("/root/LIBERO")))
# LIBERO-Plus (its own copy of LIBERO with the perturbed scenes); assets come from the volume (pipeline.py::assets)
plus_image = _local(modal.Image.debian_slim(python_version="3.10").apt_install(*APT, "libmagickwand-dev", "libexpat1", "libfontconfig1", "unzip")
                    .pip_install(*PIP, "Wand==0.6.13", "scikit-image==0.21.0").env({**ENV, "PYTHONPATH": "/root/LIBERO_PLUS"})
                    .run_commands(_clone(*LIBERO_PLUS, "/root/LIBERO_PLUS"), _config("/root/LIBERO_PLUS")))


def make_env(suite, tid, size=256):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    b = benchmark.get_benchmark_dict()[suite](); t = b.get_task(tid)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=size, camera_widths=size)
    env.seed(0)
    return b, t, env



CAMS = ("agentview", "robot0_eye_in_hand")
LIMIT = {"libero_goal": 300, "libero_10": 520}  # most steps before a run counts as failed (as in OpenVLA's test)
WAIT = [0.0] * 6 + [-1.0]


def start_states(t):
    """LIBERO's official starting states. PyTorch's safe mode, allowing only plain number arrays."""
    import numpy as np
    import torch
    from libero.libero import get_libero_path

    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.float32))]):
        return np.asarray(torch.load(os.path.join(get_libero_path("init_states"), t.problem_folder, t.init_states_file), weights_only=True))


def _worker(conn):
    """One simulator. Asks the main process for the next actions whenever it needs them."""
    import cv2
    import numpy as np

    env, key, init = None, None, None

    def look():  # the two pictures, drawn and compressed exactly like the training pictures
        out = []
        for c in CAMS:
            im = cv2.imencode(".jpg", env.env.sim.render(256, 256, camera_name=c)[::-1][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            out.append(cv2.imdecode(im, 1)[..., ::-1])
        return np.stack(out)

    while True:
        job = conn.recv()
        if job is None: break
        if key != (job["suite"], job["tid"]):
            if env is not None: env.close()
            key = (job["suite"], job["tid"]); b, t, env = make_env(*key); init = start_states(t)
            for k in env.env._observables:
                if k.endswith("_image"): env.env._observables[k].set_enabled(False); env.env._observables[k].set_active(False)
        if job["dev"]:  # practice runs use random placements, never the official starting states
            env.seed(job.get("seed_base", 100000) + 1000 * job["tid"] + job["trial"]); env.reset()
        else:
            env.reset(); env.set_init_state(init[job["trial"]])
        for _ in range(10): env.step(WAIT)
        now = look(); old, steps, ok, rec = now, 0, False, [now[0][::2, ::2]] if job.get("film") else None
        while steps < LIMIT[job["suite"]] and not ok:
            conn.send(("obs", job["task"], np.stack([old, now], 1))); acts = conn.recv()
            for k in range(job["replan"]):
                env.step(acts[k]); steps += 1; ok = bool(env.check_success())
                if ok or steps >= LIMIT[job["suite"]]: break
                if k == job["replan"] - 3: old = look()
                if rec is not None and steps % 4 == 0: rec.append(look()[0][::2, ::2])
            now = look()
        conn.send(("end", {**{k: job[k] for k in ("suite", "tid", "trial", "task")}, "success": ok, "steps": steps}, rec))


def vision(vis="vjepa", dev="cuda"):
    """V: frozen V-JEPA 2 ViT-L. Returns f: uint8 (B, 2 cameras, 2 pictures [old, now], 256, 256, 3) -> tokens averaged to 8x8, (2B, 64, 1024)."""
    import torch
    import torch.nn.functional as F
    import numpy as np
    from transformers import AutoModel

    norm = lambda v: torch.tensor(v, device=dev).view(1, 1, 3, 1, 1); MEAN, STD = norm([0.485, 0.456, 0.406]), norm([0.229, 0.224, 0.225])
    m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()

    @torch.no_grad()
    def f(x):
        px = torch.from_numpy(np.ascontiguousarray(x).reshape(-1, 2, 256, 256, 3)).to(dev).permute(0, 1, 4, 2, 3).float() / 255
        n = len(px); px = (px - MEAN) / STD
        # V-JEPA's answer depends slightly on the batch size unless it is a multiple of 16
        px = torch.cat([px.to(torch.bfloat16), px[:1].to(torch.bfloat16).expand(-n % 16, -1, -1, -1, -1)])
        h = m(pixel_values_videos=px, skip_predictor=True).last_hidden_state.float()[:n]
        return F.avg_pool2d(h.view(n, 16, 16, -1).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2).half().float()

    return f


def _drive(cfg, jobs, workers=16):
    """Runs the jobs on `workers` simulator processes and batches their requests for actions on the GPU.
    cfg: kind (direct | split), pi (checkpoint name), root (norm.npz, pca/, models/; default R), codes_file (a table of codes; each job's
    "task" is a row), blind (code set to zero), check (compare live features with the stored training features). One row per run."""
    import multiprocessing as mp
    from multiprocessing.connection import wait

    import numpy as np
    import torch

    t0 = time.time(); Q = Path(cfg.get("root", str(R))); FR = Path(cfg.get("frames", str(R / "frames"))); z = np.load(Q / "norm.npz"); dev = "cuda"; t_ = lambda a: torch.tensor(a, device=dev).float()
    pca = np.load(Q / "pca/pca.npz"); PM, PV = t_(pca["mean"]), t_(pca["V"]); mu, sd, am, asd, codes = [t_(z[k]) for k in ("mu", "sd", "am", "asd", "codes")]
    if cfg.get("codes_file"): codes = t_(np.load(Q / cfg["codes_file"])["codes"])  # each run's "task" is then a row of this table
    vf = vision(cfg.get("vision", "vjepa"), dev); lo = lambda m, f: (m.load_state_dict(torch.load(Q / f"models/{f}.pt")), m.eval())[1]
    pi = lo(T.make_pi(64), cfg["pi"]) if cfg["kind"] == "direct" else None
    if cfg["kind"] == "split":  # the split-and-ground controller (language.py::exp_a)
        import nets
        pi = lo(nets.make_split(), cfg["pi"])

    @torch.no_grad()
    def features(x):  # (B, 2 cameras, 2 pictures, 256, 256, 3) -> the same compressed, scaled features as in training
        f = vf(x)
        return (((f - PM) @ PV).half().float().view(len(x), 128, 256) - mu) / sd

    @torch.no_grad()
    def actions(x, task):
        p = features(x); y = codes[torch.tensor(task, device=dev)]
        if cfg.get("blind"): y = torch.zeros_like(y)
        with torch.autocast("cuda", torch.bfloat16): o = pi(p, y).float()
        return torch.cat([(o[..., :6] * asd + am), (o[..., 6:] > 0).float() * 2 - 1], -1).clamp(-1, 1).cpu().numpy()

    if cfg.get("check"):  # does this machine give the same features as the ones we trained on?
        import io, zipfile
        from PIL import Image
        n = cfg.get("check_name", "libero_goal__put_the_bowl_on_the_plate"); zf = zipfile.ZipFile(FR / n.split("__")[0] / f"{n.split('__')[1]}.zip"); rd = lambda s, c: np.asarray(Image.open(io.BytesIO(zf.read(f"0_{s}_{c}.jpg"))).convert("RGB"))
        x = np.stack([np.stack([np.stack([rd(s - 2, c), rd(s, c)]) for c in (0, 1)]) for s in (10, 20, 30)]); a = features(x); r = (torch.tensor(np.load(Q / f"pca/{n}.npy", mmap_mode="r")[[5, 10, 15]].reshape(3, 128, 256).astype(np.float32), device=dev) - mu) / sd
        cc = lambda p, q: round(float(torch.corrcoef(torch.stack([p.flatten(), q.flatten()]))[0, 1]), 5); b1 = torch.cat([features(x[i : i + 1]) for i in range(3)])
        print("FEATURE CHECK correlation with training features: all", cc(a, r), "| largest 64 parts", cc(a[..., -64:], r[..., -64:]), "| smallest 64", cc(a[..., :64], r[..., :64]), "| same machine, one at a time", cc(a, b1), flush=True)

    ctx = mp.get_context("spawn"); todo, rows, film, live = list(jobs), [], [], {}
    todo.sort(key=lambda j: (j["suite"], j["tid"])); groups = [todo[i :: 1] for i in range(1)][0]; pend = groups[::-1]
    for _ in range(min(workers, len(pend))):
        a, b = ctx.Pipe(); p = ctx.Process(target=_worker, args=(b,), daemon=True); p.start(); live[a] = p

    def give(c):
        if not pend: c.send(None); live.pop(c); return
        last = getattr(give, "last", {}).get(c); k = next((i for i in range(len(pend) - 1, -1, -1) if (pend[i]["suite"], pend[i]["tid"]) == last), None)
        if k is None:  # start on the task with the most runs left, so workers spread over tasks
            from collections import Counter
            n = Counter((j["suite"], j["tid"]) for j in pend); busy = Counter(getattr(give, "last", {}).values()); best = max(n, key=lambda q: n[q] / (1 + busy[q])); k = next(i for i in range(len(pend)) if (pend[i]["suite"], pend[i]["tid"]) == best)
        j = pend.pop(k); give.last = {**getattr(give, "last", {}), c: (j["suite"], j["tid"])}; c.send(j)

    for c in list(live): give(c)
    while live:
        asks = []
        for c in wait(list(live), timeout=120):
            try: m = c.recv()
            except EOFError: raise RuntimeError("a simulator process died")
            if m[0] == "obs": asks.append((c, m[1], m[2]))
            else:
                rows.append(m[1]); film += [(m[1], m[2])] if m[2] else []
                if len(rows) % 50 == 0: print(f"{len(rows)}/{len(jobs)} runs, success {np.mean([r['success'] for r in rows]):.2f}, {time.time() - t0:.0f}s", flush=True)
                give(c)
        if asks:
            o = actions(np.stack([a[2] for a in asks]), [a[1] for a in asks])
            for a, x in zip(asks, o): a[0].send(x)
    return {"cfg": cfg, "rows": rows, "seconds": time.time() - t0, "film": [(r, np.stack(f)) for r, f in film]}


TASKS = {"libero_goal": list(range(10)), "libero_10": list(range(10))}  # task i of libero_10 is instruction 10 + i


def plan(suites, trials, dev, replan, film=0):
    return [{"suite": s, "tid": i, "trial": k, "task": i + (0 if s == "libero_goal" else 10), "dev": dev, "replan": replan, "film": k < film} for s in suites for i in TASKS[s] for k in range(trials)]


def show(r):
    import numpy as np
    from math import sqrt

    for s in ("libero_goal", "libero_10"):
        v = [x["success"] for x in r["rows"] if x["suite"] == s]
        if not v: continue
        n, p, z = len(v), np.mean(v), 1.96; c, w = (p + z * z / 2 / n) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
        per = {i: round(float(np.mean([x["success"] for x in r["rows"] if x["suite"] == s and x["tid"] == i])), 2) for i in range(10)}
        print(f"{r['cfg'].get('name')} {s}: {p:.1%} [{c - w:.1%}, {c + w:.1%}] of {n} | per task {per}")
