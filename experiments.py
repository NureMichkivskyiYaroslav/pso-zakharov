from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pso import Params, pso

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
SEEDS = range(20)
SUCCESS = 1e-6
BASE = Params()


def series(label, prm):
    runs = [pso(replace(prm, seed=s)) for s in SEEDS]
    b = np.array([r.best_f for r in runs])
    row = {
        "label": label,
        "best": float(b.min()),
        "mean": float(b.mean()),
        "std": float(b.std()),
        "median": float(np.median(b)),
        "worst": float(b.max()),
        "success": int((b < SUCCESS).sum()),
        "iters": float(np.mean([r.iterations for r in runs])),
        "evals": float(np.mean([r.evaluations for r in runs])),
        "sec": float(np.mean([r.seconds for r in runs])),
    }
    L = max(len(r.history) for r in runs)
    h = np.array([r.history + [r.history[-1]] * (L - len(r.history)) for r in runs])
    print(f"{label:28s} median {row['median']:.2e} mean {row['mean']:.2e} ok {row['success']}/{len(runs)} "
          f"iters {row['iters']:.0f} {row['sec']:.2f}s", flush=True)
    return row, runs, h


def plot(curves, title, file, xmax=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, h in curves:
        med = np.median(h, axis=0)
        ax.plot(np.log10(np.maximum(med, 1e-30)), label=label, lw=1.5)
    ax.set_xlabel("ітерація")
    ax.set_ylabel("lg f (медіана best-so-far, 20 запусків)")
    ax.set_title(title)
    if xmax:
        ax.set_xlim(0, xmax)
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / file, dpi=130)
    plt.close(fig)


def group(name, configs, title, xmax=None):
    rows, curves = [], []
    for label, prm in configs:
        row, _, h = series(label, prm)
        rows.append(row)
        curves.append((label, h))
    plot(curves, title, f"{name}.png", xmax)
    return rows


def exp_base():
    row, runs, h = series("база", BASE)
    best = min(runs, key=lambda r: r.best_f)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in runs:
        ax.plot(np.log10(np.maximum(r.history, 1e-30)), lw=0.8, alpha=.6)
    ax.set_xlabel("ітерація")
    ax.set_ylabel("lg f (best-so-far)")
    ax.set_title("Базовий gbest-PSO, 20 запусків")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "base.png", dpi=130)
    plt.close(fig)
    return {
        "row": row,
        "runs": [{"seed": s, "best_f": r.best_f, "f0": r.history[0]} for s, r in zip(SEEDS, runs)],
        "best_x": best.best_x.tolist(),
        "best_f": best.best_f,
        "worst_x": max(runs, key=lambda r: r.best_f).best_x.tolist(),
    }


def exp_params():
    return {
        "w": group("param_w", [(f"ω = {w}", replace(BASE, w=w)) for w in (0.4, 0.6, 0.7298, 0.9)],
                   "Вплив інерції ω"),
        "n": group("param_n", [(f"{n} частинок", replace(BASE, particles=n)) for n in (10, 20, 40, 80, 120)],
                   "Вплив розміру рою"),
        "init": group("param_init", [
            ("x0 у [-5, 10]", BASE),
            ("x0 у [5, 10]", replace(BASE, init_low=5, init_high=10)),
            ("x0 у [-5, -3]", replace(BASE, init_low=-5, init_high=-3)),
            ("x0 у [-1, 1]", replace(BASE, init_low=-1, init_high=1)),
        ], "Вплив початкових позицій"),
    }


def exp_stop():
    cfg = [(f"{n} ітерацій", replace(BASE, iterations=n)) for n in (500, 1000, 2000, 3000, 5000)]
    cfg += [("|Δbest| < 1e-8 за 100 іт.", replace(BASE, iterations=20000, stop="stall"))]
    rows = []
    for label, prm in cfg:
        row, runs, _ = series(label, prm)
        row["stall_stops"] = sum(r.stop_reason == "stall" for r in runs)
        row["iters_min"] = min(r.iterations for r in runs)
        row["iters_max"] = max(r.iterations for r in runs)
        row["stuck_iters"] = [r.iterations for r in runs if r.best_f > SUCCESS]
        rows.append(row)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s, c in zip((0, 1, 2), ("C0", "C1", "C2")):
        r = pso(replace(BASE, seed=s, iterations=20000, stop="stall"))
        full = pso(replace(BASE, seed=s, iterations=5000))
        ax.plot(np.log10(np.maximum(full.history, 1e-30)), c=c, lw=0.8, alpha=.5)
        ax.plot(np.log10(np.maximum(r.history, 1e-30)), c=c, lw=1.8, label=f"seed {s}: зупинка на ітерації {r.iterations}")
        ax.axvline(r.iterations, c=c, ls="--", lw=0.8)
    ax.axhline(-8, c="gray", ls=":", lw=1)
    ax.set_xlabel("ітерація")
    ax.set_ylabel("lg f (best-so-far)")
    ax.set_title("Зупинка за |Δbest| < 1e-8 протягом 100 ітерацій (тонка лінія: 5000 ітерацій)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "stop.png", dpi=130)
    plt.close(fig)
    return rows


def main():
    which = sys.argv[1:] or ["base", "params", "stop"]
    path = OUT / "report_data.json"
    data = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    data["setup"] = {"particles": BASE.particles, "iterations": BASE.iterations, "w": BASE.w,
                     "c1": BASE.c1, "c2": BASE.c2, "vmax": BASE.vmax, "dim": BASE.dim,
                     "runs": len(SEEDS), "success": SUCCESS}
    for name in which:
        print(f"== {name}", flush=True)
        data[name] = {"base": exp_base, "params": exp_params, "stop": exp_stop}[name]()
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
