"""GA: kromozom = ağırlık vektörü (float listesi). Operatörler: turnuva seçimi, aritmetik crossover,
Gauss mutasyonu, elitizm."""
import random


def tournament(pop, fits, k, rng):
    cand = rng.sample(range(len(pop)), k)
    return pop[min(cand, key=lambda i: fits[i])]          # fitness düşük = iyi


def arithmetic_crossover(a, b, rng):
    alpha = rng.random()
    return ([alpha * x + (1 - alpha) * y for x, y in zip(a, b)],
            [(1 - alpha) * x + alpha * y for x, y in zip(a, b)])


def gaussian_mutation(ind, rate, sigma, lo, hi, rng):
    return [min(hi, max(lo, g + rng.gauss(0, sigma))) if rng.random() < rate else g for g in ind]


def run_ga(fitness_fn, init_fn, n_genes, pop_size=16, generations=10, tournament_k=3,
           cx_rate=0.9, mut_rate=0.3, mut_sigma=0.15, elite=2, lo=0.0, hi=3.0,
           repair=None, seed=0):
    """Dönüş: (en iyi birey, en iyi fitness, geçmiş[(nesil, en_iyi, ortalama)], toplam fitness çağrısı)"""
    rng = random.Random(seed)
    repair = repair or (lambda x: x)
    pop = [repair(init_fn(rng)) for _ in range(pop_size)]
    evals, history = 0, []
    best, best_f = None, float("inf")
    for gen in range(generations + 1):
        fits = [fitness_fn(ind) for ind in pop]
        evals += len(pop)
        for ind, f in zip(pop, fits):
            if f < best_f:
                best, best_f = list(ind), f
        history.append((gen, best_f, sum(fits) / len(fits)))
        if gen == generations:
            break
        order = sorted(range(len(pop)), key=lambda i: fits[i])
        new = [list(pop[i]) for i in order[:elite]]                    # elitizm
        while len(new) < pop_size:
            p1, p2 = tournament(pop, fits, tournament_k, rng), tournament(pop, fits, tournament_k, rng)
            c1, c2 = arithmetic_crossover(p1, p2, rng) if rng.random() < cx_rate else (list(p1), list(p2))
            for c in (c1, c2):
                new.append(repair(gaussian_mutation(c, mut_rate, mut_sigma, lo, hi, rng)))
        pop = new[:pop_size]
    return best, best_f, history, evals
