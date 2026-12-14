"""Kısıtlı GA: w_i >= 0 ve sum(w) <= 1  =>  h, admissible özelliklerin konveks kombinasyonu
=> admissible kalır (özellikler admissible ise!)."""
from ga import run_ga


def repair_simplex(w):
    w = [max(0.0, x) for x in w]            # negatif olmasın
    s = sum(w)
    if s > 1.0:
        w = [x / s for x in w]              # toplamı 1'e ölçekle
    return w


def init_simplex(n):
    def f(rng):
        w = [rng.random() for _ in range(n)]
        s = sum(w)
        k = rng.uniform(0.5, 1.0)
        return [x / s * k for x in w]
    return f


def run_constrained_ga(fitness_fn, n_genes, **kw):
    return run_ga(fitness_fn, init_simplex(n_genes), n_genes, lo=0.0, hi=1.0,
                  repair=repair_simplex, **kw)
