"""The "split and ground" controller of the held-out-composition experiment (language.py::exp_a).

make_split: The instruction input y is one row of a table:
[skill one-hot (NS) | object phrase vector (DP) | target phrase vector (DP)]. Each phrase vector becomes a query that
attends over the 128 V-JEPA tokens; the attended features (not the phrase vector itself) go to the policy, with a role
embedding. The policy is the transformer of C (width 256, 7 layers) over visual tokens + 3 tokens + 10 action queries.
"""
import torch
import torch.nn as nn

import controller as T

NS, DP = 16, 4096


def make_split(d=256, n=7):
    class Split(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(256, d); s.pos = nn.Parameter(torch.randn(1, 128, d) * 0.02)
            s.skill = nn.Linear(NS, d)
            s.po = nn.Sequential(nn.Linear(DP, d), nn.LayerNorm(d)); s.pt = nn.Sequential(nn.Linear(DP, d), nn.LayerNorm(d))
            s.att = nn.MultiheadAttention(d, 8, batch_first=True); s.ln = nn.LayerNorm(d)
            s.role = nn.Parameter(torch.randn(3, d) * 0.02)
            s.q = nn.Parameter(torch.randn(1, T.K, d) * 0.02); s.net = T.blocks(d, n, 8); s.out = nn.Linear(d, 7)

        def forward(s, p, y):
            x = s.inp(p) + s.pos
            kv = s.ln(x)
            q = torch.stack([s.po(y[:, NS : NS + DP]), s.pt(y[:, NS + DP :])], 1)
            g = s.att(q, kv, kv, need_weights=False)[0]  # where the object and the target are
            tok = torch.cat([s.skill(y[:, :NS])[:, None], g], 1) + s.role
            return s.out(s.net(torch.cat([x, tok, s.q.expand(len(p), -1, -1)], 1))[:, -T.K :])

    return Split().to("cuda")
