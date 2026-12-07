"""Cost at test time (the Cost paragraph): time and GPU memory of one call of the agent on an A10G, and of the Qwen3 instruction read.

modal run agent/latency.py

bench: the call as the simulator tests make it (V-JEPA batch padded to 16 clips). bench_unpadded: the same encoder on just the
2 clips of one call, and how close its features are to the padded ones. The paper reports the unpadded call.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import modal  # noqa: E402

import controller as T  # noqa: E402
import sim as M  # noqa: E402

app = modal.App("frozen-agent-latency")
vol, R = T.vol, T.R
image = M.sim_image


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def bench():
    import numpy as np
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time(); dev = "cuda"; out = {"gpu": torch.cuda.get_device_name(0)}
    t_ = lambda a: torch.tensor(a, device=dev).float()
    z, pca = np.load(R / "norm.npz"), np.load(R / "pca/pca.npz")
    PM, PV = t_(pca["mean"]), t_(pca["V"]); mu, sd, am, asd, codes = [t_(z[k]) for k in ("mu", "sd", "am", "asd", "codes")]
    vf = M.vision("vjepa", dev)
    pi = T.make_pi(64); pi.load_state_dict(torch.load(R / "models/pi_long_last_0.pt")); pi.eval()
    y = codes[:1]
    x = np.random.default_rng(0).integers(0, 256, (1, 2, 2, 256, 256, 3), dtype=np.uint8)  # 2 cameras x [old, now]

    @torch.no_grad()
    def enc(x):
        return (((vf(x) - PM) @ PV).half().float().view(len(x), 128, 256) - mu) / sd

    @torch.no_grad()
    def head(p):
        with torch.autocast("cuda", torch.bfloat16): o = pi(p, y).float()
        return torch.cat([(o[..., :6] * asd + am), (o[..., 6:] > 0).float() * 2 - 1], -1).clamp(-1, 1).cpu().numpy()

    def timed(f, n, warm):
        for _ in range(warm): f()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ms = []
        for _ in range(n):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); f(); b.record(); torch.cuda.synchronize(); ms.append(a.elapsed_time(b))
        return {"mean_ms": round(float(np.mean(ms)), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2), "n": n, "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)}

    p = enc(x)
    out["full_call"] = timed(lambda: head(enc(x)), 300, 50)  # uint8 pictures in, 10 actions out on the CPU
    out["vjepa_only"] = timed(lambda: enc(x), 300, 50)
    out["head_only"] = timed(lambda: head(p), 300, 50)
    with FlopCounterMode(display=False) as fc: enc(x)
    out["gflop_vjepa"] = round(fc.get_total_flops() / 1e9, 1)
    with FlopCounterMode(display=False) as fc: head(p)
    out["gflop_head"] = round(fc.get_total_flops() / 1e9, 2)
    del vf, pi; torch.cuda.empty_cache()
    prompt = "Robot task: put the bowl on the plate. The robot should"
    for mid in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"):
        tok = AutoTokenizer.from_pretrained(mid); m = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to(dev).eval()
        ids = tok("\n" + prompt, add_special_tokens=False, return_tensors="pt").to(dev)
        L = m.config.num_hidden_layers
        m.model.layers = m.model.layers[: L - 2]  # only the layers the controller's state needs (up to layer L-3, as lt_states.extract)

        @torch.no_grad()
        def emb():  # last-token state, copied to the CPU like a cached code
            return m.model(**ids, use_cache=False).last_hidden_state[0, -1].float().cpu()

        out[mid] = timed(emb, 50, 5)
        del m; torch.cuda.empty_cache()
    out["seconds"] = time.time() - t0
    return out


@app.function(image=image, gpu="A10G", cpu=4, memory=32768, timeout=1200, volumes={"/vol": vol})
def bench_unpadded():
    """sim.vision pads every V-JEPA batch to a multiple of 16 clips (so features don't depend on batch size). At batch 1 that is 16 clips for 2 cameras.
    Here: the same encoder and preprocessing on just the 2 clips, timed the same way, plus how close its features are to the padded ones."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.flop_counter import FlopCounterMode
    from transformers import AutoModel

    t0 = time.time(); dev = "cuda"; out = {"gpu": torch.cuda.get_device_name(0)}
    t_ = lambda a: torch.tensor(a, device=dev).float()
    z, pca = np.load(R / "norm.npz"), np.load(R / "pca/pca.npz")
    PM, PV = t_(pca["mean"]), t_(pca["V"]); mu, sd, am, asd, codes = [t_(z[k]) for k in ("mu", "sd", "am", "asd", "codes")]
    m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256", dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    norm = lambda v: torch.tensor(v, device=dev).view(1, 1, 3, 1, 1); MEAN, STD = norm([0.485, 0.456, 0.406]), norm([0.229, 0.224, 0.225])
    pi = T.make_pi(64); pi.load_state_dict(torch.load(R / "models/pi_long_last_0.pt")); pi.eval(); y = codes[:1]
    padded = M.vision("vjepa", dev)

    @torch.no_grad()
    def vf(x):
        px = torch.from_numpy(np.ascontiguousarray(x).reshape(-1, 2, 256, 256, 3)).to(dev).permute(0, 1, 4, 2, 3).float() / 255
        n = len(px); px = ((px - MEAN) / STD).to(torch.bfloat16)
        h = m(pixel_values_videos=px, skip_predictor=True).last_hidden_state.float()
        return F.avg_pool2d(h.view(n, 16, 16, -1).permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2).half().float()

    @torch.no_grad()
    def call(x):
        p = (((vf(x) - PM) @ PV).half().float().view(len(x), 128, 256) - mu) / sd
        with torch.autocast("cuda", torch.bfloat16): o = pi(p, y).float()
        return torch.cat([(o[..., :6] * asd + am), (o[..., 6:] > 0).float() * 2 - 1], -1).clamp(-1, 1).cpu().numpy()

    def timed(f, n, warm):
        for _ in range(warm): f()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ms = []
        for _ in range(n):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); f(); b.record(); torch.cuda.synchronize(); ms.append(a.elapsed_time(b))
        return {"mean_ms": round(float(np.mean(ms)), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2), "n": n, "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20)}

    x = np.random.default_rng(0).integers(0, 256, (1, 2, 2, 256, 256, 3), dtype=np.uint8)
    out["full_call_unpadded"] = timed(lambda: call(x), 300, 50)
    out["vjepa_unpadded"] = timed(lambda: vf(x), 300, 50)
    with FlopCounterMode(display=False) as fc: vf(x)
    out["gflop_vjepa_unpadded"] = round(fc.get_total_flops() / 1e9, 1)
    a, b = vf(x).flatten(), padded(x).flatten()
    out["feature_corr_unpadded_vs_padded"] = round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 5)
    out["seconds"] = time.time() - t0
    return out


@app.local_entrypoint()
def main():
    a, b = bench.spawn(), bench_unpadded.spawn()
    r = a.get(); r["unpadded"] = b.get(); print(json.dumps(r, indent=1))
    out = T.DATA.parent / "results/run"; out.mkdir(parents=True, exist_ok=True); (out / "latency.json").write_text(json.dumps(r, indent=1))
