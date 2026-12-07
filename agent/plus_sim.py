"""LIBERO-Plus simulator worker. Runs inside the Modal containers, which hold the LIBERO-Plus code at /root/LIBERO_PLUS.
Same loop as sim._worker. The differences: the scene comes from a LIBERO-Plus variant, the starting state follows LIBERO-Plus's own file rule,
and LIBERO-Plus sensor noise is applied to the third-person camera, as its env wrapper does to the image it returns."""
import os
import re

ROOT = "/root/LIBERO_PLUS/libero/libero"


def _unzip_part(args):
    import zipfile
    z, names, out = args
    with zipfile.ZipFile(z) as f:
        for n in names: f.extract(n, out)
    return len(names)


def link_assets(z="/vol/libero_plus/zip/assets.zip", out="/tmp/lpa", procs=16):
    """LIBERO-Plus finds its assets next to its code. Unpack the zip from the volume to this machine's local disk
    (in parallel), then link the folder holding scenes/ there."""
    import multiprocessing as mp
    import time
    import zipfile
    if os.path.exists(f"{ROOT}/assets"): return
    t0 = time.time()
    with zipfile.ZipFile(z) as f: names = [n for n in f.namelist() if not n.endswith("/")]
    for d in {os.path.dirname(n) for n in names}: os.makedirs(os.path.join(out, d), exist_ok=True)  # make folders first: parallel workers race on them
    with mp.Pool(procs) as p: p.map(_unzip_part, [(z, names[i::procs], out) for i in range(procs)])
    top = next(d for d, subs, _ in os.walk(out) if "scenes" in subs)
    os.symlink(top, f"{ROOT}/assets")
    print(f"assets: {len(names)} files unpacked in {time.time() - t0:.0f}s from {top}", flush=True)


def init_file(folder, name):
    """Which starting-state file a variant uses: a copy of LIBERO-Plus Benchmark.get_task_init_states. Returns (path, single_state)."""
    f = name
    if "_language_" in f: f = f.split("_language_")[0]
    elif "_view_" in f: f = f.split("_view_")[0]
    else:
        if "_table_" in f: f = re.sub(r"_table_\d+", "", f)
        if "_tb_" in f: f = re.sub(r"_tb_\d+", "", f)
        if "_light_" in f: f = f.split("_light_")[0]
    single = "_add_" in name or "_level" in name  # layout variants: one state, kept under libero_newobj/
    return os.path.join(ROOT, "init_files", *(("libero_newobj",) if single else ()), folder, f + ".pruned_init"), single


def instruction(folder, name):
    """The instruction from the BDDL file the scene is built from (never from the file name: LIBERO-Plus issue #64)."""
    import libero.libero.envs.bddl_utils as B

    return B.get_problem_info(os.path.join(ROOT, "bddl_files", folder, name.split("_view_")[0] + ".bddl"))["language_instruction"]


def load_init(folder, name):
    import numpy as np
    import torch

    path, single = init_file(folder, name)
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.float32))]):
        x = np.asarray(torch.load(path, weights_only=True))
    return x.reshape(1, -1) if single else x


def make_env(folder, name, size=256):
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=os.path.join(ROOT, "bddl_files", folder, name + ".bddl"), camera_heights=size, camera_widths=size)
    env.seed(0)
    return env


def add_noise(img, level):
    """LIBERO-Plus ControlEnv.step: the same function and strength, on the image as robosuite returns it (before our vertical flip)."""
    import numpy as np
    from PIL import Image
    from libero.libero.envs import env_wrapper as W

    x = Image.fromarray(img)
    if level <= 10: y = W.motion_blur(x, severity=level)
    elif level <= 20: y = W.gaussian_blur(x, severity=level - 10)
    elif level <= 30: y = W.zoom_blur(x, severity=level - 20)
    elif level <= 40: y = W.fog(x, severity=level - 30)
    else: y = W.glass_blur(x, severity=level - 40)
    return np.ascontiguousarray(np.asarray(y).astype(np.uint8))


def worker(conn):
    import cv2
    import numpy as np
    import sim as M

    env, key, init = None, None, None

    def look():  # as sim._worker: both cameras, drawn and compressed like the training pictures; noise on the third-person camera only
        out = []
        for c in M.CAMS:
            im = env.env.sim.render(256, 256, camera_name=c)
            if c == "agentview" and env.noise: im = add_noise(im, env.noise)
            im = cv2.imencode(".jpg", im[::-1][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            out.append(cv2.imdecode(im, 1)[..., ::-1])
        return np.stack(out)

    while True:
        job = conn.recv()
        if job is None: break
        if key != (job["suite"], job["tid"]):
            if env is not None: env.close()
            key = (job["suite"], job["tid"]); env = make_env(*key); init = load_init(*key)
            for k in env.env._observables:
                if k.endswith("_image"): env.env._observables[k].set_enabled(False); env.env._observables[k].set_active(False)
        env.reset(); env.set_init_state(init[job["trial"]])
        np.random.seed(job["noise_seed"])  # the noise draws are fixed per variant
        step = env.env.step  # robosuite's step: LIBERO-Plus's wrapper would add noise to an image we don't request (and fail without it)
        for _ in range(10): step(M.WAIT)
        now = look()
        old, steps, ok = now, 0, False
        while steps < M.LIMIT[job["suite"]] and not ok:
            conn.send(("obs", job["task"], np.stack([old, now], 1))); acts = conn.recv()
            for k in range(job["replan"]):
                step(acts[k]); steps += 1; ok = bool(env.check_success())
                if ok or steps >= M.LIMIT[job["suite"]]: break
                if k == job["replan"] - 3: old = look()
            now = look()
        conn.send(("end", {**{k: job[k] for k in ("suite", "tid", "trial", "task")}, "success": ok, "steps": steps}, None))
