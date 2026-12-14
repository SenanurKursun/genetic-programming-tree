"""Rastgele ağırlık araması: GA ile AYNI sayıda fitness çağrısı (eşit bütçe)."""
import random


def random_search(fitness_fn, init_fn, budget, repair=None, seed=0):
    rng = random.Random(seed)
    repair = repair or (lambda x: x)
    best, best_f = None, float("inf")
    for _ in range(budget):
        w = repair(init_fn(rng))
        f = fitness_fn(w)
        if f < best_f:
            best, best_f = w, f
    return best, best_f
