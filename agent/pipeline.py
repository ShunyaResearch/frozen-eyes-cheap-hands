"""The agent and its LIBERO-Plus results: Tables 1 and 2, the per-axis figure, the standard-LIBERO results,
the released-evaluator text and the MiniLM task picker. Run the steps in this order (README: what each costs):

modal run agent/pipeline.py::assets          # LIBERO-Plus scene assets (6.4 GB) to the volume, CPU only
modal run agent/pipeline.py::render          # re-draw the LIBERO-Goal and LIBERO-Long demonstrations at 256x256
modal run agent/pipeline.py::encode          # V-JEPA 2 features of every moment, and the PCA to 256 numbers
modal run agent/pipeline.py::text            # Qwen3-8B states of the 452 training wordings
modal run agent/pipeline.py::stats           # feature and action scaling, the codes z of the 20 instructions
modal run agent/pipeline.py::train_base      # Base: C on the original demonstrations, seeds 0-2 (and the no-instruction copy)
modal run agent/pipeline.py::encode_augmented  # the augmented copy of every moment
modal run agent/pipeline.py::render_rand     # the re-rendered copy: random textures, lights and side camera per demo
modal run agent/pipeline.py::encode_rand     # its features, with stronger augmentation
modal run agent/pipeline.py::language        # paraphrases, MiniLM task picks and the codes of the test instructions
modal run agent/pipeline.py::train           # + augmentation, + re-rendering, + paraphrases (final), seeds 0-2
modal run agent/pipeline.py::final           # the locked LIBERO-Plus test and standard LIBERO, all rows of Tables 1-2
modal run agent/pipeline.py::review          # run after the locked test: one-hot label on the final agent; Base without feature noise (robot start)

Each step's results are written to results/run/. python analysis/tables.py results/run then builds the tables.
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal  # noqa: E402

import controller as T  # noqa: E402
import sim as M  # noqa: E402

app = modal.App("frozen-agent")
vol, R = T.vol, T.R
image = T.gpu_image.add_local_file(str(T.DATA / "final_subset.json"), "/root/final_subset.json")
DATA, OUT = T.DATA, T.DATA.parent / "results/run"
FINAL, DEV = DATA / "final_subset.json", DATA / "dev_subset.json"  # locked test; development set (only its sentences are used here, to keep them out of training)
FINAL_CODES, FINAL_CODES_B1, BUGGY_CODES, LABEL_CODES = "final_codes.npz", "final_codes_b1.npz", "final_codes_buggy.npz", "final_codes_label_b1.npz"


def save(name, r):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.json").write_text(json.dumps(r, indent=1, default=float)); return r


# =====================================================================
# 1. LIBERO-Plus assets
# =====================================================================
@app.function(image=modal.Image.debian_slim(python_version="3.10").pip_install("huggingface_hub==0.36.0").add_local_python_source(*T.SRC), cpu=4, memory=8192, timeout=1200, volumes={"/vol": vol})
def fetch_assets():
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    dst = "/vol/libero_plus/zip"  # one big file on the volume (fast); each simulator machine unpacks it to its own disk
    if Path(f"{dst}/assets.zip").exists(): return {"skipped": True, "seconds": 0}
    hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset", local_dir=dst)
    vol.commit()
    return {"seconds": time.time() - t0, "bytes": Path(f"{dst}/assets.zip").stat().st_size}


@app.local_entrypoint()
def assets():
    print(fetch_assets.remote())


# =====================================================================
# 2. Training pictures and features
# =====================================================================
def _render(job):
    """One task: every demo redrawn at 256x256 from its saved simulator states, every 2nd control step (10 pictures a second), side and wrist
    camera, flipped upright. states[t] is the simulator just BEFORE actions[t], so picture t lines up with action t. Also stores the actions
    and a check: how different the redrawn picture is from the 128x128 one stored in the demo."""
    import cv2, h5py, numpy as np
    from huggingface_hub import hf_hub_download
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite, tid = job; t0 = time.time()
    t = benchmark.get_benchmark_dict()[suite]().get_task(tid); out = R / f"frames/{suite}"; out.mkdir(parents=True, exist_ok=True)
    name = t.bddl_file[:-5]; dst = out / f"{name}.npz"
    if dst.exists(): return suite, name, 0.0, 0
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file), camera_heights=256, camera_widths=256); env.seed(0); env.reset()
    act, ee, grip, length, diff, n = [], [], [], [], [], 0
    tmp = out / f"{name}.tmp"
    path = hf_hub_download("yifengzhu-hf/LIBERO-datasets", f"{suite}/{name}_demo.hdf5", repo_type="dataset", local_dir="/tmp/ds")
    with h5py.File(path, "r") as h, zipfile.ZipFile(tmp, "w") as z:
        d = h["data"]; keys = sorted(d, key=lambda k: int(k.split("_")[1]))
        for k in keys:
            g = d[k]; S = g["states"][:]; env.reset(); env.set_init_state(S[0]); T = len(S); D = []
            for s in range(0, T, 2):
                env.sim.set_state_from_flattened(S[s]); env.sim.forward()
                im = [env.sim.render(256, 256, camera_name=c)[::-1] for c in M.CAMS]
                for c, x in enumerate(im): z.writestr(f"{k.split('_')[1]}_{s}_{c}.jpg", cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()); n += 1
                if s and s % 20 == 0:  # stored picture s-1 was taken after action s-1, i.e. at states[s]
                    o = g["obs/agentview_rgb"][s - 1][::-1].astype(float); D.append(np.abs(cv2.resize(im[0], (128, 128), interpolation=cv2.INTER_AREA).astype(float) - o).mean())
            act.append(g["actions"][:]); ee.append(g["obs/ee_states"][:]); grip.append(g["obs/gripper_states"][:]); length.append(T); diff.append(np.mean(D) if D else np.nan)
    tmp.rename(out / f"{name}.zip"); env.close(); os.remove(path)
    np.savez(dst, actions=np.concatenate(act).astype(np.float32), ee=np.concatenate(ee).astype(np.float32), gripper=np.concatenate(grip).astype(np.float32), length=np.array(length), diff=np.array(diff), language=t.language)
    return suite, name, time.time() - t0, n


@app.function(image=M.sim_image, gpu="A10G", cpu=16, memory=32768, timeout=3300, volumes={"/vol": vol})
def render_clean():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time(); jobs = [(s, i) for s in ("libero_goal", "libero_10") for i in range(10)]; rows = []
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_render, jobs): print(*r, flush=True); rows.append(r)
    vol.commit()
    return {"tasks": rows, "seconds": time.time() - t0}


@app.local_entrypoint()
def render():
    save("render", render_clean.remote())


@app.function(image=image, gpu="A10G", cpu=8, memory=32768, timeout=3000, volumes={"/vol": vol}, max_containers=1)
def encode_features(limit=0):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel

    t0 = time.time(); R = Path("/vol/libero"); (R / "feat").mkdir(exist_ok=True); (R / "pca").mkdir(exist_ok=True)
    m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    norm = lambda v: torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1)
    mean, std = norm([0.485, 0.456, 0.406]), norm([0.229, 0.224, 0.225])
    tasks = sorted(R.glob("frames/*/*.zip")); tasks = tasks[: limit or None]; clips = 0; log = []
    for z_path in tasks:
        name = f"{z_path.parent.name}__{z_path.stem}"; out = R / f"feat/{name}.npy"
        if (R / f"feat/{name}.stats.npz").exists(): continue
        L = np.load(z_path.with_suffix(".npz"))["length"]; t = time.time()
        moments = [(d, s) for d, T in enumerate(L) for s in range(0, T, 2)]
        z = zipfile.ZipFile(z_path); lock = __import__("threading").Lock()

        def dec(x):
            with lock: b = z.read(x)
            return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

        feat = np.empty((len(moments), 2, 64, 1024), np.float16); tr = np.array([d % 10 != 9 for d, _ in moments]); cov = torch.zeros(1024, 1024, device="cuda", dtype=torch.float64); mu = torch.zeros(1024, device="cuda", dtype=torch.float64); n = 0
        with ThreadPoolExecutor(8) as ex:
            for k in range(0, len(moments), 64):
                b = moments[k : k + 64]
                names = [f"{d}_{s}_{c}.jpg" for d, s in b for c in (0, 1)] + [f"{d}_{max(s - 2, 0)}_{c}.jpg" for d, s in b for c in (0, 1)]
                x = np.stack(list(ex.map(dec, names))); now, old = x[: len(b) * 2], x[len(b) * 2 :]
                px = torch.from_numpy(np.stack([old, now], 1)).to("cuda").permute(0, 1, 4, 2, 3).float() / 255  # (2B, 2 pictures, 3, 256, 256)
                with torch.no_grad():
                    h = m(pixel_values_videos=((px - mean) / std).to(torch.bfloat16), skip_predictor=True).last_hidden_state.float()
                h = F.avg_pool2d(h.view(len(h), 16, 16, -1).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)  # (2B, 64, 1024)
                feat[k : k + len(b)] = h.view(len(b), 2, 64, 1024).half().cpu().numpy(); clips += len(h)
                u = h.view(len(b), -1, 1024)[torch.from_numpy(tr[k : k + len(b)]).to("cuda")].reshape(-1, 1024).double(); mu += u.sum(0); cov += u.T @ u; n += len(u)
        assert np.isfinite(feat[::50].astype(np.float32)).all()
        np.save(out, feat); np.savez(R / f"feat/{name}.stats.npz", cov=cov.cpu().numpy(), mu=mu.cpu().numpy(), n=n); vol.commit()
        log.append((name, len(moments), round(time.time() - t, 1))); print(*log[-1], f"{time.time() - t0:.0f}s", flush=True)
    res = {"clips": clips, "encode_seconds": time.time() - t0, "log": log}
    if not limit:
        S = [np.load(f) for f in sorted((R / "feat").glob("*.stats.npz"))]; N = sum(int(s["n"]) for s in S); mu = sum(s["mu"] for s in S) / N; C = sum(s["cov"] for s in S) / N - np.outer(mu, mu)
        w, V = np.linalg.eigh(C); keep = V[:, -256:]; res["pca_keeps"] = float(w[-256:].sum() / w.sum())
        np.savez(R / "pca/pca.npz", mean=mu.astype(np.float32), V=keep.astype(np.float32)); M, K = torch.tensor(mu, device="cuda").float(), torch.tensor(keep, device="cuda").float()
        for f in sorted((R / "feat").glob("*.npy")):
            x = np.load(f, mmap_mode="r"); o = np.empty((*x.shape[:3], 256), np.float16)
            for k in range(0, len(x), 1024): o[k : k + 1024] = ((torch.tensor(np.array(x[k : k + 1024]), device="cuda").float() - M) @ K).half().cpu().numpy()
            np.save(R / "pca" / f.name, o)
        vol.commit(); res["files"] = len(list((R / "pca").glob("*__*.npy"))); res["GB_full"] = sum(f.stat().st_size for f in (R / "feat").glob("*.npy")) / 1e9; res["GB_small"] = sum(f.stat().st_size for f in (R / "pca").glob("*.npy")) / 1e9
    res["seconds"] = time.time() - t0
    return res


@app.local_entrypoint()
def encode():
    r = encode_features.remote(); save("encode", {k: v for k, v in r.items() if k != "log"})


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=3000, volumes={"/vol": vol})
def wording_states():
    """Qwen3-8B state of every training wording (data/train_wordings.json: the original sentence first, then 23 from a small grammar)."""
    import numpy as np

    import qwen_states

    t0 = time.time(); L = T.languages(); TW = json.load(open("/root/train_wordings.json"))
    a = [(k, w) for k in L for w in TW[k]]
    Y = qwen_states.extract([f"Robot task: {w}. The robot should" for _, w in a], batch=32); assert np.isfinite(Y).all()
    np.savez(R / "wording_states.npz", states=Y, task=np.array([t for t, _ in a])); vol.commit()
    return {"wordings": len(a), "seconds": time.time() - t0}


@app.local_entrypoint()
def text():
    print(wording_states.remote())


@app.function(image=image, gpu="A10G", cpu=4, memory=24576, timeout=600, volumes={"/vol": vol}, max_containers=1)
def make_stats():
    """Saves what the simulator test needs: feature scaling, action scaling and the sentence codes of the 20 original instructions."""
    import numpy as np

    D = T.load()
    X = T.texts(D["lang"])
    np.savez(R / "norm.npz", mu=D["mu"].cpu().numpy(), sd=D["sd"].cpu().numpy(), am=D["am"], asd=D["asd"], codes=X["orig"].cpu().numpy(), lang=np.array(D["lang"]))
    vol.commit()
    return {k: list(v.shape) for k, v in (("mu", D["mu"]), ("codes", X["orig"]))}


@app.local_entrypoint()
def stats():
    print(make_stats.remote())


# =====================================================================
# 3. Base controller (original demonstrations only)
# =====================================================================
@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=2700, volumes={"/vol": vol}, max_containers=4)
def train_long(seed, epochs=40, quick=False, blind=False):
    """C on the original demonstrations: feature noise up to 1.0, a random training wording each time, 40 passes, last weights kept.
    blind: never told the instruction (the no-instruction control in language.py)."""
    import math

    import torch

    t0 = time.time()
    D, X = T.setup()
    F, task, A, M, tr, va = D["F"], D["task"], D["A"], D["M"], torch.tensor(D["tr"], device="cuda"), torch.tensor(D["va"], device="cuda")
    P, orig = (lambda i: F[i].float()), lambda i: X["orig"][task[i]]
    word = lambda i: X["words"][X["first"][task[i]] + (torch.rand(len(i), device="cuda") * X["count"][task[i]]).long()]
    if blind:  # never told the instruction
        word = orig = lambda i: torch.zeros(len(i), 64, device="cuda")
    noisy = lambda x: x + torch.rand(len(x), 1, 1, device="cuda") * torch.randn_like(x)
    torch.manual_seed(200 + seed)
    net = T.make_pi(64)
    opt, epochs, n = torch.optim.AdamW(net.parameters(), T.LR, weight_decay=0.05), 1 if quick else epochs, 0
    total = epochs * (len(tr) // T.BS)
    torch.manual_seed(seed)
    val = lambda: float(T.act_err(T.gather(lambda i: net(P(i), orig(i)), va, 256), A[va], M[va])[0].mean())
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - T.BS + 1, T.BS):
            i = o[k : k + T.BS]
            for g in opt.param_groups: g["lr"] = T.LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16): l = T.act_loss(net(noisy(P(i)), word(i)), A[i], M[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        net.eval()
        if e % 10 == 9 or quick: print(f"pass {e + 1} held-out error {val():.4f} {time.time() - t0:.0f}s", flush=True)
    out = {"seed": seed, "last": val()}
    if not quick: (R / "models").mkdir(exist_ok=True); torch.save(net.state_dict(), R / f"models/pi_long_last_{'blind_' if blind else ''}{seed}.pt"); vol.commit()
    out["seconds"] = time.time() - t0
    print(out, flush=True)
    return out


@app.local_entrypoint()
def train_base(seeds: str = "0,1,2", blind: bool = True, quick: bool = False):
    """pi_long_last_<seed> (Base row), and pi_long_last_blind_0 (no instruction)."""
    args = [(int(s), 40, quick, False) for s in seeds.split(",")] + ([(0, 40, quick, True)] if blind else [])
    save("train_base", list(train_long.starmap(args)))


# =====================================================================
# 4. Training data: augmented copy, re-rendered copy, paraphrases
# =====================================================================
def augment(px, g):
    """px: (N clips, 2 pictures, 3, H, W) in 0-1 on the GPU. One draw per clip, shared by its 2 pictures (pixel noise excepted). Ranges in the paper's appendix."""
    import torch
    import torch.nn.functional as F
    import torchvision.io as tio
    import torchvision.transforms.v2.functional as TF

    N, H, dev = len(px), px.shape[-1], px.device
    rnd = lambda: torch.rand(N, generator=g, device=dev)
    U = lambda lo, hi: lo + (hi - lo) * rnd()
    v = lambda t: t.view(N, 1, 1, 1, 1)
    x = px.clone()
    do, s, ox, oy = rnd() < 0.8, U(0.8, 1.0), rnd(), rnd()  # crop and shift
    for i in do.nonzero().flatten().tolist():
        c = int(round(s[i].item() * H)); x0, y0 = int(ox[i].item() * (H - c)), int(oy[i].item() * (H - c))
        x[i] = F.interpolate(x[i][:, :, y0 : y0 + c, x0 : x0 + c], size=(H, H), mode="bilinear", antialias=True, align_corners=False)
    do = (rnd() < 0.8).float(); b, c_, sa, hu = U(0.6, 1.4), U(0.6, 1.4), U(0.6, 1.4), U(-0.05, 0.05)  # colour
    lum = lambda t: (0.299 * t[:, :, 0:1] + 0.587 * t[:, :, 1:2] + 0.114 * t[:, :, 2:3])
    x = (x * v(1 + do * (b - 1))).clamp(0, 1)
    m = lum(x).mean((-1, -2), keepdim=True); x = ((x - m) * v(1 + do * (c_ - 1)) + m).clamp(0, 1)
    gy = lum(x); x = (gy + (x - gy) * v(1 + do * (sa - 1))).clamp(0, 1)
    for i in do.nonzero().flatten().tolist(): x[i] = TF.adjust_hue(x[i], float(hu[i]))
    do, sg = rnd() < 0.3, U(0.1, 2.0)  # blur
    for i in do.nonzero().flatten().tolist(): x[i] = TF.gaussian_blur(x[i], kernel_size=[13, 13], sigma=[float(sg[i])] * 2)
    do, q = rnd() < 0.3, (15 + rnd() * 46).long().clamp(max=60)  # JPEG, on the CPU
    for i in do.nonzero().flatten().tolist():
        u8 = (x[i] * 255).round().byte().cpu()
        x[i] = torch.stack([tio.decode_jpeg(tio.encode_jpeg(p, quality=int(q[i]))) for p in u8]).to(dev).float() / 255
    do, sg = (rnd() < 0.3).float(), U(0.01, 0.08)  # pixel noise, its own draw for each picture
    x = x + v(do * sg) * torch.randn(x.shape, generator=g, device=dev)
    return x.clamp(0, 1)


def augment_strong(px, g):
    """For the re-rendered copy: augment(), then motion blur (p 0.25) and haze (p 0.2). One draw per clip, shared by its 2 pictures."""
    import math

    import torch
    import torch.nn.functional as F

    x = augment(px, g); N, H, dev = len(x), x.shape[-1], x.device
    rnd = lambda: torch.rand(N, generator=g, device=dev)
    do, ln, ang = rnd() < 0.25, (3 + rnd() * 13).long().clamp(max=15), rnd() * math.pi
    for i in do.nonzero().flatten().tolist():
        L_ = int(ln[i]) | 1; k = torch.zeros(L_, L_, device=dev); c = L_ // 2
        for t in torch.linspace(-c, c, 4 * L_, device=dev):
            k[int(round(c + float(t) * math.sin(float(ang[i])))), int(round(c + float(t) * math.cos(float(ang[i]))))] = 1
        k = (k / k.sum()).expand(3, 1, L_, L_)
        x[i] = F.conv2d(F.pad(x[i], (c, c, c, c), mode="replicate"), k, groups=3)
    do, st = rnd() < 0.2, 0.1 + 0.4 * rnd()
    if do.any():
        m = F.interpolate(torch.rand(N, 1, 4, 4, generator=g, device=dev), size=(H, H), mode="bicubic", align_corners=False).clamp(0, 1)
        a = (do.float() * st).view(N, 1, 1, 1) * m  # (N, 1, H, W), same for both pictures
        x = x * (1 - a[:, None]) + 0.85 * a[:, None]
    return x.clamp(0, 1)


@app.function(image=image, gpu="A10G", cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol}, max_containers=1)
def encode_aug(src="frames", dst="pca_aug", strong=False):
    """Same clips and V-JEPA settings as encode(), one augmented copy, compressed with the same PCA (not refitted)."""
    import hashlib
    import io
    import threading
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel

    t0 = time.time(); out_dir = R / dst; out_dir.mkdir(exist_ok=True); aug = augment_strong if strong else augment
    m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    nm = lambda v: torch.tensor(v, device="cuda").view(1, 1, 3, 1, 1); mean, std = nm([0.485, 0.456, 0.406]), nm([0.229, 0.224, 0.225])
    pca = np.load(R / "pca/pca.npz"); PM, PV = torch.tensor(pca["mean"], device="cuda"), torch.tensor(pca["V"], device="cuda")
    tasks = sorted(R.glob(f"{src}/*/*.zip")); log = []
    for z_path in tasks:
        name = f"{z_path.parent.name}__{z_path.stem}"; out = out_dir / f"{name}.npy"
        if out.exists(): continue
        g = torch.Generator(device="cuda"); g.manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
        L = np.load(R / "frames" / z_path.parent.name / f"{z_path.stem}.npz")["length"]; t = time.time()  # moment layout from the clean files
        moments = [(d, s) for d, T_ in enumerate(L) for s in range(0, T_, 2)]
        z = zipfile.ZipFile(z_path); lock = threading.Lock()

        def dec(x):
            with lock: b = z.read(x)
            return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))

        feat = np.empty((len(moments), 2, 64, 256), np.float16)
        with ThreadPoolExecutor(8) as ex:
            for k in range(0, len(moments), 64):
                b = moments[k : k + 64]
                names = [f"{d}_{s}_{c}.jpg" for d, s in b for c in (0, 1)] + [f"{d}_{max(s - 2, 0)}_{c}.jpg" for d, s in b for c in (0, 1)]
                x = np.stack(list(ex.map(dec, names))); now, old = x[: len(b) * 2], x[len(b) * 2 :]
                px = torch.from_numpy(np.stack([old, now], 1)).to("cuda").permute(0, 1, 4, 2, 3).float() / 255
                pa = aug(px, g)
                with torch.no_grad():
                    h = m(pixel_values_videos=((pa - mean) / std).to(torch.bfloat16), skip_predictor=True).last_hidden_state.float()
                h = F.avg_pool2d(h.view(len(h), 16, 16, -1).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
                h = h.half().float()  # the clean features were stored as fp16 before compressing
                feat[k : k + len(b)] = ((h - PM) @ PV).view(len(b), 2, 64, 256).half().cpu().numpy()
        assert np.isfinite(feat[::50].astype(np.float32)).all()
        np.save(out, feat); vol.commit()
        clean = np.load(R / f"pca/{name}.npy", mmap_mode="r")[::20].astype(np.float32); a = feat[::20].astype(np.float32)
        log.append({"task": name, "moments": len(moments), "seconds": round(time.time() - t, 1), "clean_std": float(clean.std()), "aug_std": float(a.std()),
                    "corr_clean_vs_aug": float(np.corrcoef(clean.ravel(), a.ravel())[0, 1])})
        print(log[-1], flush=True)
    return {"gpu": torch.cuda.get_device_name(), "log": log, "seconds": time.time() - t0}


@app.local_entrypoint()
def encode_augmented():
    save("encode_aug", encode_aug.remote("frames", "pca_aug", False))


def _quat_mul(a, b):
    import numpy as np
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _proc_texture(rng, h, w):
    """A procedurally generated texture (our own; nothing from LIBERO-Plus): plain, gradient, checker, smooth noise or stripes."""
    import cv2
    import numpy as np
    c1, c2 = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3); kind = rng.integers(5); yy, xx = np.mgrid[0:h, 0:w]
    if kind == 0: m = np.zeros((h, w))
    elif kind == 1: m = (yy / max(h - 1, 1)) if rng.random() < 0.5 else (xx / max(w - 1, 1))
    elif kind == 2: s = int(rng.integers(4, 64)); m = ((yy // s + xx // s) % 2).astype(float)
    elif kind == 3:
        r = int(rng.integers(2, 16)); m = cv2.resize(rng.random((r, r)), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    else:
        s = int(rng.integers(4, 48)); m = ((((xx if rng.random() < 0.5 else yy) // s) % 2)).astype(float)
    return (c1 * (1 - m[..., None]) + c2 * m[..., None]).clip(0, 255).astype(np.uint8)


class Randomiser:
    """Per-demo scene randomisation on a LIBERO env (textures of floor/wall/table surfaces, lights, side camera). Defaults saved once."""

    def __init__(self, env):
        import numpy as np
        m = env.sim.model; self.env = env
        names = [m.geom_id2name(i) or "" for i in range(m.ngeom)]
        tex = set()
        for i, n in enumerate(names):
            if any(k in n.lower() for k in ("floor", "wall", "table")) and m.geom_matid[i] >= 0 and m.mat_texid[m.geom_matid[i]] >= 0:
                tex.add(int(m.mat_texid[m.geom_matid[i]]))
        self.tex = sorted(tex); self.surfaces = sorted({n for i, n in enumerate(names) if any(k in n.lower() for k in ("floor", "wall", "table")) and m.geom_matid[i] >= 0})
        self.tex_default = {t: np.array(self._bitmap(m, t)) for t in self.tex}
        self.light = {k: np.array(getattr(m, k)) for k in ("light_diffuse", "light_ambient", "light_pos")}
        self.cam = m.camera_name2id("agentview"); self.cam_default = (np.array(m.cam_pos[self.cam]), np.array(m.cam_quat[self.cam]), float(m.cam_fovy[self.cam]))

    @staticmethod
    def _bitmap(m, t):
        h, w, a = int(m.tex_height[t]), int(m.tex_width[t]), int(m.tex_adr[t])
        return m.tex_rgb[a : a + h * w * 3].reshape(h, w, 3)

    def apply(self, rng):
        import numpy as np
        m = self.env.sim.model; info = {}
        tex_on = rng.random() < 0.8; info["textures"] = bool(tex_on)
        for t in self.tex:
            b = self._bitmap(m, t); b[:] = _proc_texture(rng, *b.shape[:2]) if tex_on else self.tex_default[t]
        light_on = rng.random() < 0.8; info["light"] = bool(light_on)
        m.light_diffuse[:] = self.light["light_diffuse"]; m.light_ambient[:] = self.light["light_ambient"]; m.light_pos[:] = self.light["light_pos"]
        if light_on:
            n = len(m.light_diffuse)
            m.light_diffuse[:] = (self.light["light_diffuse"] * rng.uniform(0.4, 1.6, (n, 1)) * rng.uniform(0.8, 1.2, (n, 3))).clip(0, 1)
            m.light_ambient[:] = rng.uniform(0, 0.4, (n, 1)).repeat(3, 1); m.light_pos[:] = self.light["light_pos"] + rng.uniform(-0.5, 0.5, (n, 3))
        cam_on = rng.random() < 0.7; info["camera"] = bool(cam_on); p0, q0, f0 = self.cam_default
        m.cam_pos[self.cam], m.cam_quat[self.cam], m.cam_fovy[self.cam] = p0, q0, f0
        if cam_on:
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax); a = np.deg2rad(rng.uniform(0, 10))
            m.cam_pos[self.cam] = p0 + rng.uniform(-0.08, 0.08, 3); m.cam_quat[self.cam] = _quat_mul(q0, np.r_[np.cos(a / 2), ax * np.sin(a / 2)]); m.cam_fovy[self.cam] = f0 + rng.uniform(-5, 5)
        if self.env.sim._render_context_offscreen is None: self.env.sim.render(16, 16, camera_name="agentview")
        import mujoco
        ctx = self.env.sim._render_context_offscreen; ctx.gl_ctx.make_current()
        for t in self.tex: mujoco.mjr_uploadTexture(m._model, ctx.con, t)  # robosuite's own upload passes its wrapper and fails
        return info


def _render_rand(job):
    """One task: every demo redrawn from its saved simulator states (as _render), with one random scene draw per demo."""
    import hashlib
    import zipfile

    import cv2
    import h5py
    import numpy as np
    from huggingface_hub import hf_hub_download

    suite, tid, out_root = job
    t0 = time.time(); b, t, env = M.make_env(suite, tid); name = t.bddl_file[:-5]
    out = Path(out_root) / suite; out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.zip").exists(): return {"task": name, "skipped": True}
    path = hf_hub_download("yifengzhu-hf/LIBERO-datasets", f"{suite}/{name}_demo.hdf5", repo_type="dataset", local_dir="/tmp/ds")
    ref = np.load(R / "frames" / suite / f"{name}.npz")["length"]; n, infos = 0, []
    tmp = out / f"{name}.tmp"
    with h5py.File(path, "r") as h, zipfile.ZipFile(tmp, "w") as z:
        d = h["data"]; keys = sorted(d, key=lambda k: int(k.split("_")[1]))
        lengths = [len(d[k]["states"]) for k in keys]
        assert lengths == list(ref[: len(keys)]), (name, lengths[:3], list(ref[:3]))
        env.reset(); rz = Randomiser(env)
        for k in keys:
            S = d[k]["states"][:]; env.reset(); env.set_init_state(S[0])
            rng = np.random.default_rng(int(hashlib.sha256(f"{name}/{k}".encode()).hexdigest()[:8], 16)); infos.append(rz.apply(rng))
            for s in range(0, len(S), 2):
                env.sim.set_state_from_flattened(S[s]); env.sim.forward()
                for c, cam in enumerate(M.CAMS):
                    x = env.sim.render(256, 256, camera_name=cam)[::-1]
                    z.writestr(f"{k.split('_')[1]}_{s}_{c}.jpg", cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()); n += 1
    tmp.rename(out / f"{name}.zip")
    env.close(); os.remove(path)
    return {"task": name, "pictures": n, "seconds": round(time.time() - t0, 1), "draws": infos, "surfaces": rz.surfaces, "textures": len(rz.tex)}


@app.function(image=M.sim_image, gpu="A10G", cpu=16, memory=32768, timeout=3300, volumes={"/vol": vol})
def render_randomised():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time(); out = str(R / "frames_rand")
    jobs = [(s, i, out) for s in ("libero_goal", "libero_10") for i in range(10)]
    res = []
    with ProcessPoolExecutor(min(16, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_render_rand, jobs):
            print(r, flush=True); res.append(r)
    vol.commit()
    return {"seconds": time.time() - t0, "tasks": res}


@app.local_entrypoint()
def render_rand():
    save("render_rand", render_randomised.remote())


@app.local_entrypoint()
def encode_rand():
    save("encode_rand", encode_aug.remote("frames_rand", "pca_rand", True))


STYLES = [
    "Reword it using different words and a different word order, keeping the meaning exactly.",
    "Say it the way a person would casually ask a friend out loud.",
    "Say it very politely and with more words, adding some harmless context about why.",
    "Keep the request but add one unrelated sentence before or after it (for example about the weather or the time).",
    "Say it as briefly as possible, like a short note.",
    "Describe the end result the person wants to see, instead of the action.",
]
GEN_PROMPT = ("A household robot has to do this task: \"{task}\"\n{style}\nWrite 10 different versions, one per line, numbered 1 to 10. "
              "Each version must ask for exactly the same task with the same objects and places. Output only the 10 lines.")
PICK_PROMPT = "A robot can do exactly these 20 tasks:\n{tasks}\nA person says: \"{x}\"\nWhich task does the person want? Answer with the letter only."
LETTERS = [chr(ord("A") + i) for i in range(20)]
norm_s = lambda s: " ".join("".join(ch for ch in s.lower() if ch.isalnum() or ch == " ").split())


SCORE_PROMPT = "A person says to a household robot: \"{x}\"\nIn plain words, the task is:"


@app.function(image=M.plus_image, gpu="A10G", cpu=4, memory=49152, timeout=3000, volumes={"/vol": vol})
def make_language(dev_lang, final_lang):
    """Paraphrases: Qwen3-8B writes 10 per style, 6 styles, for each of the 20 instructions. Three task matchers are compared on them (their task is known);
    the best (MiniLM) filters them and picks the task for the test language variants (the "+ MiniLM picker" result). Then the codes z of
    the paraphrases and of the test instructions. Test sentences are read from their scene files by script only, and never returned or printed."""
    import re

    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    import goal as Lc
    import plus_sim
    import qwen_states as lt_states
    t0 = time.time(); LANG = json.load(open("/root/languages.json")); TW = json.load(open("/root/train_wordings.json"))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B"); m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16).to("cuda").eval()
    chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tok.padding_side = "left"; gen = []
    for t, task in enumerate(LANG):
        torch.manual_seed(1000 + t)
        ids = tok([chat(GEN_PROMPT.format(task=task, style=st)) for st in STYLES], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(): g = m.generate(**ids, max_new_tokens=600, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id)
        for si in range(len(STYLES)):
            for line in tok.decode(g[si, ids["input_ids"].shape[1] :], skip_special_tokens=True).splitlines():
                mm = re.match(r"\s*\d+[.)]\s*(.+)", line)
                if mm: gen.append((t, si, mm.group(1).strip().strip('"')))
    test_sent = [plus_sim.instruction(v["suite"], v["name"]) for v in dev_lang + final_lang]; fin_s = test_sent[len(dev_lang) :]
    G = [x for _, _, x in gen]; Gt = np.array([t for t, _, _ in gen])
    # matcher 1: Qwen picks a letter
    letter_ids = [tok.convert_tokens_to_ids(c) for c in LETTERS]; task_list = "\n".join(f"{c}. {s}" for c, s in zip(LETTERS, LANG))

    def m_letter(xs):
        out = []
        for x in xs:
            ids = tok(chat(PICK_PROMPT.format(tasks=task_list, x=x)), return_tensors="pt").to("cuda")
            with torch.no_grad(): out.append(int(m(**ids).logits[0, -1].float()[letter_ids].argmax()))
        return np.array(out)

    # matcher 2: Qwen scores each of the 20 task sentences as the answer (mean log-probability per token)
    tok.padding_side = "right"
    cand = [tok(" " + s + ".", add_special_tokens=False)["input_ids"] for s in LANG]

    def m_score(xs):
        out = []
        for x in xs:
            pre = tok(SCORE_PROMPT.format(x=x), add_special_tokens=False)["input_ids"]
            seqs = [pre + c for c in cand]; L_ = max(map(len, seqs))
            ids = torch.tensor([s + [tok.pad_token_id] * (L_ - len(s)) for s in seqs], device="cuda"); att = (torch.arange(L_, device="cuda")[None] < torch.tensor([len(s) for s in seqs], device="cuda")[:, None]).long()
            with torch.no_grad(): lp = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits.float(), -1)
            sc = [float(lp[k, torch.arange(len(pre) - 1, len(pre) - 1 + len(c), device="cuda"), torch.tensor(c, device="cuda")].mean()) for k, c in enumerate(cand)]
            out.append(int(np.argmax(sc)))
        return np.array(out)

    # matcher 3: small sentence model, nearest training wording
    mt = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); mm_ = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to("cuda").eval()

    def emb(v):
        out = []
        for k in range(0, len(v), 256):
            b = mt(v[k : k + 256], padding=True, truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad(): h = mm_(**b).last_hidden_state
            out.append(torch.nn.functional.normalize((h * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True), dim=-1))
        return torch.cat(out)

    Wl = [(LANG.index(k), w) for k, ws in TW.items() for w in ws] + [(t, s) for t, s in enumerate(LANG)]; E = emb([w for _, w in Wl]); Wt = np.array([t for t, _ in Wl])
    m_nn = lambda xs: Wt[(emb(xs) @ E.T).argmax(1).cpu().numpy()]
    M_ = {"qwen_letter": m_letter, "qwen_score": m_score, "minilm_nearest": m_nn}
    own = {k: f(G) for k, f in M_.items()}; own_acc = {k: float((v == Gt).mean()) for k, v in own.items()}
    best = max(own_acc, key=own_acc.get)
    pf = M_[best](fin_s)
    # filter with the chosen matcher
    banned = {norm_s(x) for ws in TW.values() for x in ws} | {norm_s(x) for x in LANG}; test_norm = {norm_s(x) for x in test_sent}
    kept, seen, drop = [], set(), {"wrong_match": 0, "duplicate": 0, "matches_training": 0, "matches_test": 0}
    for (t, si, x), q in zip(gen, own[best]):
        k = norm_s(x)
        if q != t: drop["wrong_match"] += 1
        elif k in seen: drop["duplicate"] += 1
        elif k in test_norm: drop["matches_test"] += 1
        elif k in banned: drop["matches_training"] += 1
        else: kept.append((t, si, x)); seen.add(k)
    del m; torch.cuda.empty_cache()
    X = Lc.texts(); stored = np.load(R / "norm.npz")["codes"]; assert float(np.abs(X["orig"].cpu().numpy() - stored).max()) < 1e-3
    S = lt_states.extract([f"Robot task: {x}. The robot should" for _, _, x in kept], batch=8); C = X["code"](S).cpu().numpy()
    np.savez(R / "paraphrase_codes.npz", codes=C.astype(np.float32), task=np.array([t for t, _, _ in kept]), style=np.array([si for _, si, _ in kept]))
    np.savez(R / FINAL_CODES_B1, codes=np.concatenate([stored, stored[pf]]).astype(np.float32))  # rows 20+: the known task the picker chose
    Sf = lt_states.extract([f"Robot task: {x}. The robot should" for x in fin_s], batch=8)  # rows 20+: the test instruction's own code
    np.savez(R / FINAL_CODES, codes=np.concatenate([stored, X["code"](Sf).cpu().numpy()]).astype(np.float32), names=np.array([v["name"] for v in final_lang]))
    vol.commit()
    return {"generated": len(gen), "own_paraphrase_accuracy": own_acc, "chosen": best, "picker_correct_on_test": [int((pf == np.array([v["task"] for v in final_lang])).sum()), len(final_lang)],
            "kept": len(kept), "dropped": drop,
            "kept_per_task": np.bincount([t for t, _, _ in kept], minlength=20).tolist(), "kept_per_style": np.bincount([si for _, si, _ in kept], minlength=6).tolist(),
            "paraphrases": [[t, si, x] for t, si, x in kept], "seconds": time.time() - t0}


@app.local_entrypoint()
def language():
    dev = [v for v in json.loads(DEV.read_text())["variants"] if v["axis"] == "Language Instructions"]
    fin = [v for v in json.loads(FINAL.read_text())["variants"] if v["axis"] == "Language Instructions"]
    r = make_language.remote(dev, fin); save("paraphrases", r)
    print({k: v for k, v in r.items() if k != "paraphrases"})


# =====================================================================
# 5. Training with the extra data, and the codes of the released evaluator's text
# =====================================================================
@app.function(image=image, gpu="A10G", cpu=4, memory=49152, timeout=3000, volumes={"/vol": vol})
def train_aug(seed=0, epochs=40, quick=False):
    """train_long, unchanged except that each sample's features come from the clean or the augmented copy, 1:1."""
    import math

    import numpy as np
    import torch

    t0 = time.time()
    D, X = T.setup()
    F, task, A, M, tr, va = D["F"], D["task"], D["A"], D["M"], torch.tensor(D["tr"], device="cuda"), torch.tensor(D["va"], device="cuda")
    Fa = torch.empty_like(F); n0 = 0
    for f in sorted((R / "pca").glob("*__*.npy")):  # same files and order as train_modal.load()
        x = np.load(R / "pca_aug" / f.name); assert x.shape == np.load(f, mmap_mode="r").shape, f.name
        x = torch.from_numpy(x.reshape(len(x), 128, 256)).to("cuda")
        for k in range(0, len(x), 4096): c = x[k : k + 4096]; Fa[n0 + k : n0 + k + len(c)] = ((c.float() - D["mu"]) / D["sd"]).half()  # clean training statistics
        n0 += len(x)
    assert n0 == len(F)
    P, Pa, orig = (lambda i: F[i].float()), (lambda i: Fa[i].float()), (lambda i: X["orig"][task[i]])
    mix = lambda i: torch.where(torch.rand(len(i), 1, 1, device="cuda") < 0.5, Fa[i], F[i]).float()
    word = lambda i: X["words"][X["first"][task[i]] + (torch.rand(len(i), device="cuda") * X["count"][task[i]]).long()]
    noisy = lambda x: x + torch.rand(len(x), 1, 1, device="cuda") * torch.randn_like(x)
    torch.manual_seed(200 + seed)
    net = T.make_pi(64)
    opt, epochs, n = torch.optim.AdamW(net.parameters(), T.LR, weight_decay=0.05), 1 if quick else epochs, 0
    total = epochs * (len(tr) // T.BS)
    torch.manual_seed(seed)
    te = torch.tensor(D["te"], device="cuda")
    err = lambda feats, idx: float(T.act_err(T.gather(lambda i: net(feats(i), orig(i)), idx, 256), A[idx], M[idx])[0].mean())
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - T.BS + 1, T.BS):
            i = o[k : k + T.BS]
            for g in opt.param_groups: g["lr"] = T.LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16): l = T.act_loss(net(noisy(mix(i)), word(i)), A[i], M[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        net.eval()
        if e % 10 == 9 or quick: print(f"pass {e + 1} val error clean {err(P, va):.4f} augmented {err(Pa, va):.4f} {time.time() - t0:.0f}s", flush=True)
    out = {"seed": seed, "passes": epochs, "val_clean": err(P, va), "val_aug": err(Pa, va), "test_clean": err(P, te), "test_aug": err(Pa, te)}
    if not quick: torch.save(net.state_dict(), R / f"models/pi_aug_{seed}.pt"); vol.commit()
    out["seconds"] = time.time() - t0
    print(out, flush=True)
    return out


@app.function(image=image, gpu="A10G", cpu=8, memory=65536, timeout=3300, volumes={"/vol": vol})
def train_rb(seed=0, epochs=40, quick=False, para=True):
    """As train_aug, with three feature copies (clean, augmented, re-rendered) at 1/3 each, and the paraphrases added to the instruction pool.
    para=False: no paraphrases (the "+ re-rendering" row)."""
    import math

    import numpy as np
    import torch

    t0 = time.time()
    D, X = T.setup()
    F, task, A, M_, tr, va = D["F"], D["task"], D["A"], D["M"], torch.tensor(D["tr"], device="cuda"), torch.tensor(D["va"], device="cuda")

    def load_copy(folder):  # on the CPU (pinned), standardised with the clean training statistics
        out = torch.empty(F.shape, dtype=torch.float16).pin_memory(); n0 = 0; mu, sd = D["mu"].cpu(), D["sd"].cpu()
        for f in sorted((R / "pca").glob("*__*.npy")):
            x = torch.from_numpy(np.load(R / folder / f.name)); x = x.reshape(len(x), 128, 256); assert len(x) == np.load(f, mmap_mode="r").shape[0], f.name
            for k in range(0, len(x), 4096): c = x[k : k + 4096]; out[n0 + k : n0 + k + len(c)] = ((c.float() - mu) / sd).half()
            n0 += len(x)
        assert n0 == len(F); return out

    Fa, Fr = load_copy("pca_aug"), load_copy("pca_rand")
    print("copies loaded", round(time.time() - t0), "s", flush=True)

    def feats(i):  # each sample: clean, augmented or re-rendered, 1/3 each
        x = F[i].float(); ch = torch.randint(0, 3, (len(i),), device="cuda"); ic = i.cpu()
        for c, src in ((1, Fa), (2, Fr)):
            s = (ch == c).nonzero().flatten()
            if len(s): x[s] = src[ic[s.cpu()]].to("cuda", non_blocking=True).float()
        return x

    copy = lambda src: (lambda i: src[i.cpu()].to("cuda").float())
    Pz = np.load(R / "paraphrase_codes.npz"); pc, pt = torch.tensor(Pz["codes"], device="cuda"), Pz["task"]
    if not para: pc, pt = pc[:0], pt[:0]  # no paraphrases, the training wordings only
    W = torch.cat([X["words"], pc]); first, count = X["first"].cpu().numpy(), X["count"].cpu().numpy()
    pools = [list(range(first[t], first[t] + count[t])) + [len(X["words"]) + j for j in np.flatnonzero(pt == t)] for t in range(20)]
    mx = max(map(len, pools)); pool = torch.tensor([p + [p[0]] * (mx - len(p)) for p in pools], device="cuda"); plen = torch.tensor([len(p) for p in pools], device="cuda")
    word = lambda i: W[pool[task[i], (torch.rand(len(i), device="cuda") * plen[task[i]]).long()]]
    orig = lambda i: X["orig"][task[i]]
    noisy = lambda x: x + torch.rand(len(x), 1, 1, device="cuda") * torch.randn_like(x)
    torch.manual_seed(200 + seed)
    net = T.make_pi(64)
    opt, epochs, n = torch.optim.AdamW(net.parameters(), T.LR, weight_decay=0.05), 1 if quick else epochs, 0
    total = epochs * (len(tr) // T.BS)
    torch.manual_seed(seed)
    te = torch.tensor(D["te"], device="cuda"); P = lambda i: F[i].float()
    err = lambda fe, idx: float(T.act_err(T.gather(lambda i: net(fe(i), orig(i)), idx, 256), A[idx], M_[idx])[0].mean())
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - T.BS + 1, T.BS):
            i = o[k : k + T.BS]
            for g in opt.param_groups: g["lr"] = T.LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16): l = T.act_loss(net(noisy(feats(i)), word(i)), A[i], M_[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        net.eval()
        if e % 10 == 9 or quick: print(f"pass {e + 1} val clean {err(P, va):.4f} aug {err(copy(Fa), va):.4f} A {err(copy(Fr), va):.4f} {time.time() - t0:.0f}s", flush=True)
    out = {"seed": seed, "passes": epochs, "paraphrases": int(len(pc)), "pool_sizes": plen.tolist()}
    for nm, fe in (("clean", P), ("aug", copy(Fa)), ("A", copy(Fr))): out[f"val_{nm}"], out[f"test_{nm}"] = err(fe, va), err(fe, te)
    out["para"] = para
    if not quick: torch.save(net.state_dict(), R / f"models/{'pi_rb' if para else 'pi_ra'}_{seed}.pt"); vol.commit()
    out["seconds"] = time.time() - t0; print(out, flush=True)
    return out


def lplus_text(name):
    """The instruction LIBERO-Plus's released code gives the robot for a non-language variant: libero/libero/benchmark/__init__.py,
    grab_language_from_filename, same logic (the file name, underscores to spaces, perturbation settings included)."""
    x = name + ".bddl"
    if x[0].isupper(): language = " ".join(x[x.find("SCENE") + (8 if "SCENE10" in x else 7):].split("_"))
    else: language = " ".join(x.split("_"))
    return language[: language.find(".bddl")]


@app.function(image=M.plus_image, gpu="A10G", cpu=4, memory=49152, timeout=1800, volumes={"/vol": vol})
def buggy_codes(names):
    import numpy as np

    import goal as Lc
    import qwen_states as lt_states
    t0 = time.time(); X = Lc.texts(); stored = np.load(R / "norm.npz")["codes"]; assert float(np.abs(X["orig"].cpu().numpy() - stored).max()) < 1e-3
    S = lt_states.extract([f"Robot task: {lplus_text(n)}. The robot should" for n in names], batch=8)
    np.savez(R / BUGGY_CODES, codes=np.concatenate([stored, X["code"](S).cpu().numpy()]).astype(np.float32), names=np.array(names)); vol.commit()
    return {"n": len(names), "seconds": time.time() - t0}


@app.local_entrypoint()
def train(seeds: str = "0,1,2"):
    """pi_aug (+ augmentation), pi_ra (+ re-rendering), pi_rb (+ paraphrases: the final agent), and the released-evaluator codes, all at once."""
    S = [int(s) for s in seeds.split(",")]
    calls = [train_aug.spawn(s, 40, False) for s in S] + [train_rb.spawn(s, 40, False, False) for s in S] + [train_rb.spawn(s, 40, False, True) for s in S]
    V = json.loads(FINAL.read_text())["variants"]; bc = buggy_codes.spawn([v["name"] for v in V if v["axis"] != "Language Instructions"])
    save("train", [c.get() for c in calls] + [bc.get()])


# =====================================================================
# 6. Tests
# =====================================================================
@app.function(image=M.sim_image, gpu="A10G", cpu=16, memory=32768, timeout=4500, volumes={"/vol": vol})
def drive_std(cfg, jobs):
    """Standard LIBERO (original code), LIBERO's official starting states."""
    return M._drive(cfg, jobs)


@app.function(image=M.plus_image, gpu="A10G", cpu=16, memory=32768, timeout=4500, volumes={"/vol": vol})
def drive_plus(cfg, jobs):
    """LIBERO-Plus variants: same driver, LIBERO-Plus worker."""
    import plus_sim
    plus_sim.link_assets(); M._worker = plus_sim.worker
    return M._drive(cfg, jobs)


def jobs_set(all_variants, variants):
    """One run per variant. Language variants use row 20 + (index among the set's language variants) of the codes table; the others use their task's row."""
    lang = [v["name"] for v in all_variants if v["axis"] == "Language Instructions"]
    return [{"suite": v["suite"], "tid": v["name"], "trial": 0, "task": 20 + lang.index(v["name"]) if v["axis"] == "Language Instructions" else v["task"],
             "dev": False, "replan": 10, "noise_seed": int(v["id"]), "axis": v["axis"]} for v in variants]


def _save(tag, r):
    r.pop("film", None); save(tag, r)
    for su in ("libero_goal", "libero_10"):
        x = [y for y in r["rows"] if y["suite"] == su]; print(tag, su, sum(y["success"] for y in x), "/", len(x), flush=True)


@app.local_entrypoint()
def final(seeds: str = "0,1,2", what: str = "new,b1,standard,base,ladder,buggy"):
    """The locked test (1,400 LIBERO-Plus variants, data/final_subset.json) for every row, and standard LIBERO (50 official starting states per task)."""
    import hashlib
    assert hashlib.sha256(FINAL.read_bytes()).hexdigest() == "cfc6ea858935b60471d5831a68bc0ea3c3938bb1ed8e7e79bcefcad5469c6bb0"
    V = json.loads(FINAL.read_text())["variants"]; VL = [v for v in V if v["axis"] == "Language Instructions"]; W = what.split(","); calls = {}
    if "buggy" in W:  # seed 0, the 1,200 non-language variants (language variants get the same text either way)
        VB = [v for v in V if v["axis"] != "Language Instructions"]; jb = jobs_set(V, VB)
        for j, k in zip(jb, range(len(VB))): j["task"] = 20 + k
        calls["final_plus_buggy_rb0"] = drive_plus.spawn({"name": "pi_rb_0 final buggy text", "kind": "direct", "pi": "pi_rb_0", "codes_file": BUGGY_CODES}, jb)
    for s in map(int, seeds.split(",")):
        if "new" in W: calls[f"final_plus_rb{s}"] = drive_plus.spawn({"name": f"pi_rb_{s} final", "kind": "direct", "pi": f"pi_rb_{s}", "codes_file": FINAL_CODES}, jobs_set(V, V))
        if "b1" in W: calls[f"final_plus_b1_rb{s}"] = drive_plus.spawn({"name": f"pi_rb_{s} final B1", "kind": "direct", "pi": f"pi_rb_{s}", "codes_file": FINAL_CODES_B1}, jobs_set(V, VL))
        if "standard" in W: calls[f"final_standard_rb{s}"] = drive_std.spawn({"name": f"pi_rb_{s} standard", "kind": "direct", "pi": f"pi_rb_{s}", "check": s == 0}, M.plan(["libero_goal", "libero_10"], 50, False, 10))
        if "ladder" in W:
            calls[f"final_plus_aug{s}"] = drive_plus.spawn({"name": f"pi_aug_{s} final", "kind": "direct", "pi": f"pi_aug_{s}", "codes_file": FINAL_CODES}, jobs_set(V, V))
            calls[f"final_plus_ra{s}"] = drive_plus.spawn({"name": f"pi_ra_{s} final", "kind": "direct", "pi": f"pi_ra_{s}", "codes_file": FINAL_CODES}, jobs_set(V, V))
        if "base" in W: calls[f"final_plus_base{s}"] = drive_plus.spawn({"name": f"pi_long_last_{s} final", "kind": "direct", "pi": f"pi_long_last_{s}", "codes_file": FINAL_CODES}, jobs_set(V, V))
    for t, c in calls.items():
        try: _save(t, c.get())
        except Exception as e: print("RUN FAILED:", t, repr(e)[:300], flush=True)


# =====================================================================
# 7. Run after the locked test (no setting chosen on it)
# =====================================================================
@app.function(image=image, gpu="A10G", cpu=8, memory=65536, timeout=3300, volumes={"/vol": vol})
def train_label(seed=0, epochs=40, quick=False):
    """train_rb with a one-hot label (64 numbers; task t sets number t) instead of the Qwen code. Same three feature copies, same steps.
    A label has no paraphrases, so the instruction is always the label. Also writes the label codes table for the test."""
    import math

    import numpy as np
    import torch

    t0 = time.time()
    D, X = T.setup()
    F, task, A, M_, tr, va = D["F"], D["task"], D["A"], D["M"], torch.tensor(D["tr"], device="cuda"), torch.tensor(D["va"], device="cuda")

    def load_copy(folder):
        out = torch.empty(F.shape, dtype=torch.float16).pin_memory(); n0 = 0; mu, sd = D["mu"].cpu(), D["sd"].cpu()
        for f in sorted((R / "pca").glob("*__*.npy")):
            x = torch.from_numpy(np.load(R / folder / f.name)); x = x.reshape(len(x), 128, 256); assert len(x) == np.load(f, mmap_mode="r").shape[0], f.name
            for k in range(0, len(x), 4096): c = x[k : k + 4096]; out[n0 + k : n0 + k + len(c)] = ((c.float() - mu) / sd).half()
            n0 += len(x)
        assert n0 == len(F); return out

    Fa, Fr = load_copy("pca_aug"), load_copy("pca_rand")

    def feats(i):  # each sample: clean, augmented or re-rendered, 1/3 each (as train_rb)
        x = F[i].float(); ch = torch.randint(0, 3, (len(i),), device="cuda"); ic = i.cpu()
        for c, src in ((1, Fa), (2, Fr)):
            s = (ch == c).nonzero().flatten()
            if len(s): x[s] = src[ic[s.cpu()]].to("cuda", non_blocking=True).float()
        return x

    lab = torch.zeros(20, 64, device="cuda"); lab[torch.arange(20), torch.arange(20)] = 1.0
    word = orig = lambda i: lab[task[i]]
    noisy = lambda x: x + torch.rand(len(x), 1, 1, device="cuda") * torch.randn_like(x)
    torch.manual_seed(200 + seed)
    net = T.make_pi(64)
    opt, epochs, n = torch.optim.AdamW(net.parameters(), T.LR, weight_decay=0.05), 1 if quick else epochs, 0
    total = epochs * (len(tr) // T.BS)
    torch.manual_seed(seed)
    P = lambda i: F[i].float()
    err = lambda fe, idx: float(T.act_err(T.gather(lambda i: net(fe(i), orig(i)), idx, 256), A[idx], M_[idx])[0].mean())
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - T.BS + 1, T.BS):
            i = o[k : k + T.BS]
            for g in opt.param_groups: g["lr"] = T.LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16): l = T.act_loss(net(noisy(feats(i)), word(i)), A[i], M_[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        net.eval()
        if e % 10 == 9 or quick: print(f"pass {e + 1} val clean {err(P, va):.4f} {time.time() - t0:.0f}s", flush=True)
    (R / "models").mkdir(exist_ok=True); torch.save(net.state_dict(), R / f"models/pi_label_{'quick' if quick else seed}.pt")
    # label table: rows 0-19 the labels; rows 20+ the label of the task the MiniLM picker chose for each locked-test language variant
    stored = np.load(R / "norm.npz")["codes"]; b1 = np.load(R / FINAL_CODES_B1)["codes"]
    d = ((b1[20:, None] - stored[None]) ** 2).sum(-1); pf = d.argmin(1); assert float(d.min(1).max()) < 1e-10 and len(b1) == 20 + len(pf)
    L_ = lab.cpu().numpy(); np.savez(R / LABEL_CODES, codes=np.concatenate([L_, L_[pf]]).astype(np.float32)); vol.commit()
    out = {"seed": seed, "passes": epochs, "val_clean": err(P, va), "test_clean": err(P, torch.tensor(D["te"], device="cuda")), "seconds": time.time() - t0}
    print(out, flush=True)
    return out


@app.function(image=image, gpu="A10G", cpu=4, memory=49152, timeout=3000, volumes={"/vol": vol})
def train_nonoise(seed=0, epochs=40, quick=False):
    """train_long (Base) with the feature noise removed; everything else the same."""
    import math

    import torch

    t0 = time.time()
    D, X = T.setup()
    F, task, A, M_, tr, va = D["F"], D["task"], D["A"], D["M"], torch.tensor(D["tr"], device="cuda"), torch.tensor(D["va"], device="cuda")
    P, orig = (lambda i: F[i].float()), lambda i: X["orig"][task[i]]
    word = lambda i: X["words"][X["first"][task[i]] + (torch.rand(len(i), device="cuda") * X["count"][task[i]]).long()]
    torch.manual_seed(200 + seed)
    net = T.make_pi(64)
    opt, epochs, n = torch.optim.AdamW(net.parameters(), T.LR, weight_decay=0.05), 1 if quick else epochs, 0
    total = epochs * (len(tr) // T.BS)
    torch.manual_seed(seed)
    val = lambda: float(T.act_err(T.gather(lambda i: net(P(i), orig(i)), va, 256), A[va], M_[va])[0].mean())
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - T.BS + 1, T.BS):
            i = o[k : k + T.BS]
            for g in opt.param_groups: g["lr"] = T.LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16): l = T.act_loss(net(P(i), word(i)), A[i], M_[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        net.eval()
        if e % 10 == 9 or quick: print(f"pass {e + 1} held-out error {val():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save(net.state_dict(), R / f"models/pi_long_nonoise_{'quick' if quick else seed}.pt"); vol.commit()
    out = {"seed": seed, "last": val(), "seconds": time.time() - t0}
    print(out, flush=True)
    return out


@app.function(image=image, cpu=1, memory=2048, timeout=7200, volumes={"/vol": vol})
def review_remote(seeds):
    """Trains, then tests, inside Modal (a dropped local client cannot stop it). label: the whole locked test; nonoise: its 200 robot-start variants."""
    V = json.loads(Path("/root/final_subset.json").read_text())["variants"]; VR = [v for v in V if v["axis"] == "Robot Initial States"]
    tr = [train_label.spawn(s) for s in seeds] + [train_nonoise.spawn(s) for s in seeds]
    out = {"training": [c.get() for c in tr]}
    calls = {f"review_plus_label{s}": drive_plus.spawn({"name": f"pi_label_{s}", "kind": "direct", "pi": f"pi_label_{s}", "codes_file": LABEL_CODES}, jobs_set(V, V)) for s in seeds}
    calls |= {f"review_plus_nonoise{s}": drive_plus.spawn({"name": f"pi_long_nonoise_{s}", "kind": "direct", "pi": f"pi_long_nonoise_{s}", "codes_file": FINAL_CODES}, jobs_set(V, VR)) for s in seeds}
    for t, c in calls.items():
        r = c.get(); r.pop("film", None); out[t] = r
    return out


@app.local_entrypoint()
def review(seeds: str = "0,1,2"):
    r = review_remote.remote([int(s) for s in seeds.split(",")])
    save("review_train", r.pop("training"))
    for t, x in r.items(): _save(t, x)
