"""Data and training for the language experiments (LIBERO-Goal only, same recipe as the main controllers), and the code z of any sentence.

texts() is also used for the LIBERO-Plus codes: it reproduces controller.texts exactly when nothing is excluded.
"""
import math
import time

import numpy as np
import torch

import controller as T

DATA = T.R  # pca/, wording_states.npz
FRAMES = T.R / "frames"  # <suite>/<task>.npz with the demo actions
LANG = T.languages()
K, BS, LR = T.K, T.BS, T.LR


def load(suites=("libero_goal",), frac=1.0, holdout=(), seed_frac=0):
    """Features, action chunks and masks. frac < 1 keeps that fraction of each task's training demos (same subset for every run).
    holdout: task numbers whose demos are left out of training and validation entirely."""
    F, A, M, task, demo, fut = [], [], [], [], [], []
    n0 = 0
    for s in suites:
        for f in sorted(DATA.glob(f"pca/{s}__*.npy")):
            name = f.stem.split("__")[1]
            z = np.load(FRAMES / s / f"{name}.npz")
            tid = LANG.index(str(z["language"]))
            x = np.load(f)
            F.append(x.reshape(len(x), 128, 256))
            L = z["length"]
            off = np.r_[0, np.cumsum(L)]
            i = 0
            for d, T_ in enumerate(L):
                m = (T_ + 1) // 2
                a = z["actions"][off[d] : off[d + 1]]
                pad = np.concatenate([a, np.repeat(a[-1:], K, 0)]); pad[T_:, :6] = 0
                for j in range(m):
                    A.append(pad[2 * j : 2 * j + K]); M.append(np.arange(2 * j, 2 * j + K) < T_); fut.append(n0 + i + min(j + K // 2, m - 1))
                task += [tid] * m; demo += [d] * m; i += m
            assert i == len(x)
            n0 += i
    F = np.concatenate(F); demo = np.array(demo); task = np.array(task)
    tr, va, te = demo % 10 < 8, demo % 10 == 8, demo % 10 == 9
    if frac < 1:  # keep the same random subset of training demos in every run
        rng = np.random.default_rng(1000 + seed_frac)
        keep = np.zeros(len(demo), bool)
        for t in np.unique(task):
            ds = np.unique(demo[(task == t) & tr])
            chosen = rng.choice(ds, max(1, round(frac * len(ds))), replace=False)
            keep |= (task == t) & np.isin(demo, chosen)
        tr &= keep
    out = np.isin(task, list(holdout))
    tr &= ~out; va &= ~out
    A = np.stack(A); M = np.stack(M)
    sub = F[np.random.default_rng(0).choice(np.flatnonzero(tr), min(8000, int(tr.sum())), replace=False)].astype(np.float32)
    mu, sd = sub.mean((0, 1)), sub.std((0, 1))
    t = lambda a, dt=None: torch.tensor(a, device="cuda", dtype=dt)
    Fg = torch.empty(F.shape, dtype=torch.float16, device="cuda")
    mu_t, sd_t = t(mu), t(sd)
    for k in range(0, len(F), 4096):
        Fg[k : k + 4096] = ((torch.from_numpy(F[k : k + 4096]).to("cuda").float() - mu_t) / sd_t).half()
    am, asd = A[tr][..., :6].reshape(-1, 6).mean(0), A[tr][..., :6].reshape(-1, 6).std(0)
    return dict(F=Fg, mu=mu_t, sd=sd_t, A=t(np.concatenate([(A[..., :6] - am) / asd, (A[..., 6:] > 0)], -1), torch.float32), M=t(M, torch.float32), task=t(task), fut=t(np.array(fut)),
                am=am, asd=asd, tr=np.flatnonzero(tr), va=np.flatnonzero(va), te=np.flatnonzero(te), task_np=task, demo=demo)


def texts(exclude=()):
    """As lang_modal.texts: 64 numbers from a PCA fitted on the training wordings, one common scale.
    exclude: tasks whose wordings are left out of the fit (held-out tasks)."""
    z = np.load(DATA / "wording_states.npz")
    S, task = z["states"].astype(np.float64), np.array([LANG.index(str(t)) for t in z["task"]])
    fit = ~np.isin(task, list(exclude))
    mu = S[fit].mean(0)
    V = np.linalg.svd(S[fit] - mu, full_matrices=False)[2][:64]
    scale = np.sqrt((((S[fit] - mu) @ V.T) ** 2).mean())
    code = lambda v: torch.tensor(((v.astype(np.float64) - mu) @ V.T / scale).astype(np.float32), device="cuda")
    first = np.array([np.flatnonzero(task == t)[0] for t in range(20)])
    count = np.array([(task == t).sum() for t in range(20)])
    return dict(code=code, orig=code(S[first]), words=code(S), first=torch.tensor(first, device="cuda"), count=torch.tensor(count, device="cuda"))


def train_direct(D, told, word, epochs=40, seed=0, net=None, log=""):
    """The recipe of every controller: noise up to 1.0 on the input features, cosine schedule, 40 passes, last weights."""
    torch.manual_seed(200 + seed)
    net = net or T.make_pi(64)
    F, A, M = D["F"], D["A"], D["M"]
    tr = torch.tensor(D["tr"], device="cuda")
    P = lambda i: F[i].float()
    noisy = lambda x: x + torch.rand(len(x), 1, 1, device="cuda") * torch.randn_like(x)
    opt, n = torch.optim.AdamW(net.parameters(), LR, weight_decay=0.05), 0
    total = epochs * (len(tr) // BS)
    torch.manual_seed(seed)
    t0 = time.time()
    for e in range(epochs):
        net.train()
        o = tr[torch.randperm(len(tr), device="cuda")]
        for k in range(0, len(o) - BS + 1, BS):
            i = o[k : k + BS]
            for g in opt.param_groups:
                g["lr"] = LR * min(1, (n + 1) / 500) * 0.5 * (1 + math.cos(math.pi * n / total))
            with torch.autocast("cuda", torch.bfloat16):
                l = T.act_loss(net(noisy(P(i)), word(i)), A[i], M[i])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); n += 1
        if e % 10 == 9 or epochs < 5:
            print(f"{log} pass {e + 1}/{epochs} loss {l.item():.4f} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    va = torch.tensor(D["va"], device="cuda")
    err = float(T.act_err(T.gather(lambda i: net(P(i), told(i)), va, 256), A[va], M[va])[0].mean()) if len(va) else float("nan")
    return net, err, time.time() - t0
