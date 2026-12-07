"""The controller C, the training data it reads, and the instruction codes z. Imported by every Modal function.

Everything lives on one Modal volume, mounted at /vol. Under /vol/libero (R):
  frames/<suite>/<task>.zip, .npz   re-drawn demonstration pictures, actions and demo lengths   (pipeline.py::render)
  feat/, pca/<suite>__<task>.npy    V-JEPA 2 features: full, and reduced to 256 numbers per token (pipeline.py::encode)
  pca/pca.npz                       the PCA (1,024 -> 256), fitted without the held-out demos
  pca_aug/, pca_rand/               the augmented and the re-rendered copies, same layout as pca/
  wording_states.npz                Qwen3-8B states of the 452 training wordings                (pipeline.py::wording_states)
  norm.npz                          feature and action scaling, and the codes z of the 20 instructions (pipeline.py::stats)
  models/<name>.pt                  trained controllers

Splits by demo number: % 10 == 9 test, == 8 validation, the rest train.
"""
import json
from pathlib import Path

import modal

VOLUME = "frozen-agent"  # any name; created on first use
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
R = Path("/vol/libero")
DATA = Path(__file__).resolve().parent.parent / "data"
K, BS, LR = 10, 256, 3e-4  # actions per call, batch size, learning rate
SRC = ("controller", "goal", "sim", "plus_sim", "nets", "qwen_states")  # the modules every container gets

gpu_image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("torch==2.10.0", "torchvision==0.25.0", "transformers==5.15.1", "accelerate==1.12.0", "numpy<2.3", "pillow", "scipy")
             .env({"HF_HOME": "/vol/hf"})
             .add_local_file(str(DATA / "languages.json"), "/root/languages.json")
             .add_local_file(str(DATA / "train_wordings.json"), "/root/train_wordings.json")
             .add_local_python_source(*SRC))


def languages():
    """The 20 LIBERO instructions: LIBERO-Goal tasks 0-9, then LIBERO-Long (libero_10) tasks 0-9."""
    p = DATA / "languages.json"  # on this computer; in a container, the copy the image adds
    return json.loads((p if p.exists() else Path("/root/languages.json")).read_text())


def load():
    """Every moment (every 2nd control step) of every demonstration of LIBERO-Goal and LIBERO-Long: features, 10-action chunks, masks."""
    import numpy as np
    import torch

    lang = languages()
    F, A, M, task, demo = [], [], [], [], []
    for f in sorted((R / "pca").glob("*__*.npy")):
        s, name = f.stem.split("__"); z = np.load(R / f"frames/{s}/{name}.npz"); tid = lang.index(str(z["language"])); x = np.load(f)
        F.append(x.reshape(len(x), 128, 256)); L = z["length"]; off = np.r_[0, np.cumsum(L)]; i = 0
        for d, T in enumerate(L):
            m = (T + 1) // 2; a = z["actions"][off[d] : off[d + 1]]; pad = np.concatenate([a, np.repeat(a[-1:], K, 0)]); pad[T:, :6] = 0
            for j in range(m):
                A.append(pad[2 * j : 2 * j + K]); M.append(np.arange(2 * j, 2 * j + K) < T)
            task += [tid] * m; demo += [d] * m; i += m
        assert i == len(x)
    F = np.concatenate(F); demo = np.array(demo); task = np.array(task); tr, va, te = demo % 10 < 8, demo % 10 == 8, demo % 10 == 9
    A = np.stack(A); M = np.stack(M); sub = F[np.random.default_rng(0).choice(np.flatnonzero(tr), 8000, replace=False)].astype(np.float32)
    mu, sd = sub.mean((0, 1)), sub.std((0, 1)); t = lambda a, dt=None: torch.tensor(a, device="cuda", dtype=dt)
    F = torch.from_numpy(F).to("cuda"); mu, sd = t(mu), t(sd)
    for k in range(0, len(F), 4096): F[k : k + 4096] = ((F[k : k + 4096].float() - mu) / sd).half()
    am, asd = A[tr][..., :6].reshape(-1, 6).mean(0), A[tr][..., :6].reshape(-1, 6).std(0)
    return dict(F=F, mu=mu, sd=sd, A=t(np.concatenate([(A[..., :6] - am) / asd, (A[..., 6:] > 0)], -1), torch.float32), M=t(M, torch.float32), task=t(task), am=am, asd=asd,
                tr=np.flatnonzero(tr), va=np.flatnonzero(va), te=np.flatnonzero(te), task_np=task, demo=demo, lang=lang)


def texts(lang):
    """Instruction codes z: 64 numbers from a PCA fitted on the Qwen3-8B states of the training wordings, one common scale."""
    import numpy as np
    import torch

    z = np.load(R / "wording_states.npz")
    S, task = z["states"].astype(np.float64), np.array([lang.index(str(t)) for t in z["task"]])
    mu = S.mean(0)
    V = np.linalg.svd(S - mu, full_matrices=False)[2][:64]
    scale = np.sqrt((((S - mu) @ V.T) ** 2).mean())
    code = lambda v: torch.tensor(((v.astype(np.float64) - mu) @ V.T / scale).astype(np.float32), device="cuda")
    first = np.array([np.flatnonzero(task == t)[0] for t in range(20)])  # the original sentence is the first of each task
    count = np.array([(task == t).sum() for t in range(20)])
    t_ = lambda a: torch.tensor(a, device="cuda")
    return dict(code=code, orig=code(S[first]), words=code(S), first=t_(first), count=t_(count))


def setup():
    import torch

    torch.set_float32_matmul_precision("high")
    D = load()
    return D, texts(D["lang"])


def blocks(d, n, heads, drop=0.1):
    import torch.nn as nn

    return nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True), n, nn.LayerNorm(d), enable_nested_tensor=False)


def make_pi(dy=64, device="cuda"):
    """C: 128 scene tokens (256 numbers each) and the code z -> 10 actions (6 end-effector deltas, gripper). 5,779,975 parameters."""
    import torch
    import torch.nn as nn

    class Pi(nn.Module):
        def __init__(s, d=256, n=7):
            super().__init__(); s.inp = nn.Linear(256, d); s.pos = nn.Parameter(torch.randn(1, 128, d) * 0.02); s.film = nn.Sequential(nn.Linear(dy, d), nn.GELU(), nn.Linear(d, 2 * d))
            s.q = nn.Parameter(torch.randn(1, K, d) * 0.02); s.net = blocks(d, n, 8); s.out = nn.Linear(d, 7)

        def forward(s, p, y):
            a, b = s.film(y)[:, None].chunk(2, -1); x = (s.inp(p) + s.pos) * (1 + a) + b
            return s.out(s.net(torch.cat([x, s.q.expand(len(p), -1, -1)], 1))[:, -K:])

    return Pi().to(device)


def act_loss(o, a, m):
    import torch.nn.functional as F

    c = ((o[..., :6] - a[..., :6]) ** 2).mean(-1); g = F.binary_cross_entropy_with_logits(o[..., 6], a[..., 6], reduction="none")
    return ((c + 0.5 * g) * m).sum() / m.sum()


def act_err(o, a, m):  # per moment: squared error in standard units (1 = always guessing the average), and gripper accuracy
    n = m.sum(1).clamp(min=1); return (((o[..., :6] - a[..., :6]) ** 2).mean(-1) * m).sum(1) / n, (((o[..., 6] > 0).float() == a[..., 6]).float() * m).sum(1) / n


def gather(fn, idx, bs=512):
    import torch

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16): return torch.cat([fn(idx[k : k + bs]).float() for k in range(0, len(idx), bs)])
