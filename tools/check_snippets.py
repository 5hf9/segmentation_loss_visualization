"""Run every PyTorch snippet from src/content.js against test/fixtures.json.

    python3 tools/check_snippets.py

Needs PyTorch, NumPy, SciPy and Node.
"""
import json
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
code = "import('./src/content.js').then(m => console.log(JSON.stringify(m.CONTENT)))"
content = json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, check=True, capture_output=True, text=True).stdout)
cases = json.loads((ROOT / "test" / "fixtures.json").read_text())

for name, entry in content.items():
    scope = {}
    exec(entry["torch"], scope)
    runs = 0
    for case in cases:
        shape = (case["h"], case["w"])
        p = torch.tensor(case["p"], dtype=torch.float64).reshape(shape)
        target = torch.tensor(case["t"], dtype=torch.float64).reshape(shape)
        for run in (r for r in case["runs"] if r["loss"] == name):
            logits = torch.logit(p).requires_grad_()
            loss = scope[f"{name}_loss"](logits, target, **run["params"])
            loss.backward()
            grad = torch.tensor(run["grad"], dtype=torch.float64).reshape(shape) * p * (1 - p)
            torch.testing.assert_close(loss.item(), run["value"], rtol=1e-9, atol=1e-12)
            torch.testing.assert_close(logits.grad, grad, rtol=1e-9, atol=1e-12)
            runs += 1
    assert runs, f"{name}: no reference values"
    print(f"{name}: {runs} runs match")
