"""The instruction state: Qwen3-8B's last-token hidden state after layer L-3, as Constellation's extract_lt_states
(github.com/frnsco/constellation, commit cd55954), computed one layer at a time so only one layer is ever in memory.
Texts of the same token length are batched together, so there is no padding and the result matches running each text alone.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding


@torch.no_grad()
def extract(texts, model_id="Qwen/Qwen3-8B", dev="cuda", batch=64, dtype=torch.bfloat16):
    root = Path(snapshot_download(model_id, ignore_patterns=["*.gguf"]))
    cfg = AutoConfig.from_pretrained(model_id)
    cfg._attn_implementation = "sdpa"
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    index = root / "model.safetensors.index.json"
    if index.exists():
        where = json.loads(index.read_text())["weight_map"]
    else:
        where = {k: "model.safetensors" for k in safe_open(root / "model.safetensors", "pt").keys()}
    prefix = "model." if any(k.startswith("model.layers") for k in where) else ""

    def load(name):
        with safe_open(root / where[name], "pt", device=dev) as f:
            return f.get_tensor(name).to(dtype)

    # as in the repo: "\n" first, no special tokens
    ids = [tok("\n" + t, add_special_tokens=False)["input_ids"] for t in texts]
    groups = defaultdict(list)
    for i, x in enumerate(ids):
        groups[len(x)].append(i)
    batches = [g[k : k + batch] for g in groups.values() for k in range(0, len(g), batch)]
    emb = load(prefix + "embed_tokens.weight")
    H = [emb[torch.tensor([ids[i] for i in b], device=dev)].cpu() for b in batches]
    del emb
    rot = Qwen3RotaryEmbedding(cfg, device=dev)
    stop = cfg.num_hidden_layers - 3  # L_T: the hook in the repo reads this layer's output
    for n in range(stop + 1):
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(cfg, n)
        layer.load_state_dict({k: load(f"{prefix}layers.{n}.{k}") for k in layer.state_dict()}, assign=True)
        layer.eval()
        for j, h in enumerate(H):
            h = h.to(dev)
            pos = torch.arange(h.shape[1], device=dev)[None]
            h = layer(h, position_embeddings=rot(h, pos), attention_mask=None, position_ids=pos, use_cache=False)
            H[j] = (h[0] if isinstance(h, tuple) else h).cpu()
        del layer
        if n % 6 == 0:
            print(f"layer {n}/{stop}", flush=True)
    out = np.zeros((len(texts), cfg.hidden_size), np.float32)
    for b, h in zip(batches, H):
        out[b] = h[:, -1].float().numpy()
    return out
