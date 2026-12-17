"""Rastgele Ağırlık Araması (Random Search Baseline).

Amaç: GA ile birebir AYNI fitness çağrısı bütçesini (`budget`, örn. 16 * 9 = 144)
kullanarak, evrimsel operatörlerin (seçim, çaprazlama, mutasyon) gerçekten
rastgele denemeden daha iyi olup olmadığını ölçmek.
"""
import random


def random_search(fitness_fn, init_fn, budget, repair=None, seed=0):
    """`budget` kadar rastgele ağırlık vektörü dener ve en düşük fitness'lısını döndürür."""
    rng = random.Random(seed)
    repair_fn = repair or (lambda weights: weights)

    best_weights = None
    best_fitness = float("inf")

    for _ in range(budget):
        candidate_weights = repair_fn(init_fn(rng))
        candidate_fitness = fitness_fn(candidate_weights)
        if candidate_fitness < best_fitness:
            best_weights = candidate_weights
            best_fitness = candidate_fitness

    return best_weights, best_fitness
