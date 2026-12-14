"""Kişi 2 doğruluk testleri (~15 sn). Sonunda 'HEPSİ GEÇTİ' yazmalı."""
import random
from make_data import load_instances
from features import features, manhattan, misplaced, blank_distance
from puzzle import GOAL
from ga import arithmetic_crossover, gaussian_mutation, run_ga
from ga_constrained import repair_simplex, init_simplex
from fitness import make_h, fitness, is_admissible, summarize

rng = random.Random(1)
train = load_instances("data/train.json")
val = load_instances("data/val.json")

assert features(GOAL) == (0, 0, 0)
print("OK 1: hedefte özellikler 0")

for f in (manhattan, misplaced, blank_distance):
    assert all(f(i["state"]) <= i["optimal"] for i in train + val), f.__name__
print("OK 2: üç özellik de admissible (200 tahtada)")

for _ in range(1000):
    w = repair_simplex([rng.uniform(-2, 4) for _ in range(3)])
    assert min(w) >= 0 and sum(w) <= 1 + 1e-9
    w = init_simplex(3)(rng)
    assert min(w) >= 0 and sum(w) <= 1 + 1e-9
print("OK 3: kısıtlı GA negatif/toplam>1 üretmiyor")

assert is_admissible([0.5, 0.3, 0.2], train + val)       # toplam<=1 => admissible
assert not is_admissible([2.0, 0, 0], train + val)       # 2*Manhattan admissible değil
print("OK 4: toplam<=1 admissible, 2xManhattan değil")

h = make_h([1, 0, 0])
assert all(h(i["state"]) == manhattan(i["state"]) for i in train[:20])
h2 = make_h([1, 0], idx=(0, 2))                           # özellik seçimi (ablation) doğru çalışıyor
s = train[0]["state"]
assert h2(s) == manhattan(s) + 0 * blank_distance(s)
print("OK 5: make_h ve özellik seçimi (idx) doğru")

a, b = [0.0, 1.0, 2.0], [2.0, 3.0, 4.0]
c1, c2 = arithmetic_crossover(a, b, rng)
assert all(min(x, y) <= c <= max(x, y) for x, y, c in zip(a, b, c1))
m = gaussian_mutation([0.5] * 3, 1.0, 5.0, 0.0, 3.0, rng)
assert all(0.0 <= x <= 3.0 for x in m)
print("OK 6: crossover ve mutasyon sınırlar içinde")

fit = lambda w: (w[0] - 1) ** 2 + w[1] ** 2 + w[2] ** 2
_, bf, hist, _ = run_ga(fit, lambda r: [r.uniform(0, 3) for _ in range(3)], 3, pop_size=20, generations=20, seed=3)
bests = [x[1] for x in hist]
assert bf < 0.1 and all(bests[i + 1] <= bests[i] for i in range(len(bests) - 1))
print(f"OK 7: GA sahte problemde çözüme yaklaştı, elitizm çalışıyor ({bests[0]:.3f} -> {bf:.4f})")

f1 = fitness([1, 0, 0], train[:20])
assert f1 == fitness([1, 0, 0], train[:20]) and f1 > 0
print("OK 8: fitness tekrarlanabilir (aynı girdi, aynı sonuç)")
print("HEPSİ GEÇTİ")
