"""Training curves of the verifier, redrawn during training; metrics are averages over ranks."""

import json
from pathlib import Path


def plot(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(directory)
    records = []
    for line in (root / "metrics.jsonl").read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # Resuming a checkpoint may replay unsaved steps; show the latest observation.
    latest = {r["step"]: r for r in records}
    records = [latest[k] for k in sorted(latest)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, key in zip(axes.flat, ["loss", "loss_cls", "loss_rank", "loss_attn", "grad_norm", "lr"]):
        pairs = [(r["step"], r[key]) for r in records if r.get(key) is not None]
        if pairs:
            ax.plot(*zip(*pairs), marker="." if len(pairs) < 3 else None, linewidth=1)
        ax.set_title(key)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    tmp = root / "curves.tmp.png"
    fig.savefig(tmp, dpi=130)
    plt.close(fig)
    tmp.replace(root / "curves.png")
