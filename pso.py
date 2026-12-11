from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

LOW, HIGH = -5.0, 10.0
DIM = 25


def zakharov(x):
    x = np.atleast_2d(x)
    i = np.arange(1, x.shape[1] + 1)
    s = (0.5 * i * x).sum(axis=1)
    return (x ** 2).sum(axis=1) + s ** 2 + s ** 4


@dataclass
class Params:
    dim: int = DIM
    particles: int = 40
    iterations: int = 3000
    w: float = 0.7298
    c1: float = 1.49618
    c2: float = 1.49618
    vmax: float = 0.2
    stop: str = "iters"
    stall_iters: int = 100
    stall_eps: float = 1e-8
    init_low: float = LOW
    init_high: float = HIGH
    seed: int = 0


@dataclass
class Result:
    best_x: np.ndarray
    best_f: float
    iterations: int
    evaluations: int
    seconds: float
    history: list = field(default_factory=list)
    stop_reason: str = ""


def pso(prm: Params, f=zakharov, callback=None) -> Result:
    rng = np.random.default_rng(prm.seed)
    n, d = prm.particles, prm.dim
    t0 = time.perf_counter()
    vlim = prm.vmax * (HIGH - LOW)

    x = rng.uniform(prm.init_low, prm.init_high, (n, d))
    v = rng.uniform(-1, 1, (n, d)) * (HIGH - LOW) * 0.1
    fx = f(x)
    evals = n
    pbest_x, pbest_f = x.copy(), fx.copy()
    g = int(np.argmin(pbest_f))
    best_x, best_f = pbest_x[g].copy(), float(pbest_f[g])
    history = [best_f]
    if callback:
        callback(0, x, best_x, best_f)

    reason = "iterations"
    t = 0
    for t in range(1, prm.iterations + 1):
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        v = prm.w * v + prm.c1 * r1 * (pbest_x - x) + prm.c2 * r2 * (best_x - x)
        v = np.clip(v, -vlim, vlim)
        x = x + v
        out = (x < LOW) | (x > HIGH)
        x = np.clip(x, LOW, HIGH)
        v = np.where(out, 0.0, v)

        fx = f(x)
        evals += n
        better = fx < pbest_f
        pbest_x[better], pbest_f[better] = x[better], fx[better]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < best_f:
            best_x, best_f = pbest_x[g].copy(), float(pbest_f[g])
        history.append(best_f)
        if callback:
            callback(t, x, best_x, best_f)

        if prm.stop == "stall" and t >= prm.stall_iters:
            if abs(history[-1 - prm.stall_iters] - best_f) < prm.stall_eps:
                reason = "stall"
                break

    return Result(best_x, best_f, t, evals, time.perf_counter() - t0, history, reason)
