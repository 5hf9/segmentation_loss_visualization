"""Write test/fixtures.json: reference values for every loss, from PyTorch float64 autograd.

    python3 tools/make_fixtures.py

Only the formula of each loss is written here. PyTorch works out the gradients.
"""
import json
from pathlib import Path

import numpy as np
import torch

W, H = 7, 6


def bce(p, t, phi):
    return (-t * p.log() - (1 - t) * (1 - p).log()).mean()


def dice(p, t, phi, eps):
    return 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)


def tversky(p, t, phi, alpha, beta, eps):
    tp, fp, fn = (p * t).sum(), (p * (1 - t)).sum(), ((1 - p) * t).sum()
    return 1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def f1(p, t, phi):
    return tversky(p, t, phi, 0.5, 0.5, 0.5)


def iou(p, t, phi, eps):
    tp = (p * t).sum()
    return 1 - (tp + eps) / (p.sum() + t.sum() - tp + eps)


def focal(p, t, phi, alpha, gamma):
    return (-alpha * t * (1 - p) ** gamma * p.log() - (1 - alpha) * (1 - t) * p**gamma * (1 - p).log()).mean()


def boundary(p, t, phi):
    return (phi * p).mean()


RUNS = [
    (bce, {}),
    (dice, {"eps": 1}),
    (tversky, {"alpha": 0.3, "beta": 0.7, "eps": 0.5}),
    (tversky, {"alpha": 0.8, "beta": 0.1, "eps": 0.5}),
    (f1, {}),
    (iou, {"eps": 1}),
    (focal, {"alpha": 0.25, "gamma": 2}),
    (focal, {"alpha": 0.6, "gamma": 0}),
    (boundary, {}),
]


def boundary_map(t):
    """Signed distance by brute force, as an independent check on src/geometry.js."""
    phi = np.zeros(t.shape)
    if t.min() == t.max():
        return phi
    for y, x in np.ndindex(t.shape):
        ys, xs = np.nonzero(t != t[y, x])
        d = np.hypot(ys - y, xs - x).min()
        phi[y, x] = 1 - d if t[y, x] else d
    return phi


blob = np.zeros((H, W), dtype=int)
blob[1:5, 2:5] = 1
blob[3, 5] = 1
rng = np.random.default_rng(0)

cases = []
for name, t in [("a small object", blob), ("an empty truth", blob * 0), ("a full truth", blob * 0 + 1)]:
    p = rng.uniform(0.05, 0.95, (H, W)).round(4)
    phi = boundary_map(t)
    runs = []
    for loss, params in RUNS:
        tp = torch.tensor(p, dtype=torch.float64, requires_grad=True)
        value = loss(tp, torch.tensor(t, dtype=torch.float64), torch.tensor(phi), **params)
        value.backward()
        runs.append({"loss": loss.__name__, "params": params, "value": value.item(), "grad": tp.grad.flatten().tolist()})
    cases.append({"name": name, "w": W, "h": H, "p": p.flatten().tolist(), "t": t.flatten().tolist(), "phi": phi.flatten().tolist(), "runs": runs})

out = Path(__file__).parent.parent / "test" / "fixtures.json"
out.write_text(json.dumps(cases, indent=1) + "\n")
print(f"wrote {len(cases)} cases to {out}")
