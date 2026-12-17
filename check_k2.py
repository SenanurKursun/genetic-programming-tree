"""Kişi 2 Doğruluk (Sanity) Testleri (~15 sn).

Kodlarda değişiklik yapıldığında temel kuralların (admissibility, operatör sınırları,
elitizm, tekrarlanabilirlik) bozulmadığını doğrulamak için çalıştırılır.
Sonunda 'HEPSİ GEÇTİ' yazmalıdır.
"""
import random

from make_data import load_instances
from features import features, manhattan, misplaced, blank_distance
from puzzle import GOAL
from ga import arithmetic_crossover, gaussian_mutation, run_ga
from ga_constrained import repair_simplex, init_simplex
from fitness import make_h, fitness, is_admissible

rng = random.Random(1)
train_instances = load_instances("data/train.json")
val_instances = load_instances("data/val.json")

# 1. Hedef tahtada tüm sezgisel özellikler 0 olmalı.
assert features(GOAL) == (0, 0, 0)
print("OK 1: hedefte özellikler 0")

# 2. Üç özelliğin de tek başına admissible olduğunu (h <= optimal) 200 tahtada doğrula.
for feature_fn in (manhattan, misplaced, blank_distance):
    assert all(feature_fn(inst["state"]) <= inst["optimal"] for inst in train_instances + val_instances), feature_fn.__name__
print("OK 2: üç özellik de admissible (200 tahtada)")

# 3. Kısıtlı GA onarım ve başlangıç fonksiyonları w >= 0 ve sum(w) <= 1 kuralını bozmamalı.
for _ in range(1000):
    repaired = repair_simplex([rng.uniform(-2, 4) for _ in range(3)])
    assert min(repaired) >= 0 and sum(repaired) <= 1 + 1e-9
    sampled = init_simplex(3)(rng)
    assert min(sampled) >= 0 and sum(sampled) <= 1 + 1e-9
print("OK 3: kısıtlı GA negatif/toplam>1 üretmiyor")

# 4. Pozitif kontrol: toplam <= 1 admissible olmalı; negatif kontrol: 2*Manhattan admissible olmamalı.
assert is_admissible([0.5, 0.3, 0.2], train_instances + val_instances)
assert not is_admissible([2.0, 0, 0], train_instances + val_instances)
print("OK 4: toplam<=1 admissible, 2xManhattan değil")

# 5. make_h hem tam vektörle hem de ablation için alt küme indeksleriyle (idx) doğru çalışmalı.
h_manhattan = make_h([1, 0, 0])
assert all(h_manhattan(inst["state"]) == manhattan(inst["state"]) for inst in train_instances[:20])
h_subset = make_h([1, 0], idx=(0, 2))
sample_state = train_instances[0]["state"]
assert h_subset(sample_state) == manhattan(sample_state) + 0 * blank_distance(sample_state)
print("OK 5: make_h ve özellik seçimi (idx) doğru")

# 6. Aritmetik çaprazlama ebeveynler arasında kalmalı, mutasyon [lo, hi] aralığını aşmamalı.
parent_a, parent_b = [0.0, 1.0, 2.0], [2.0, 3.0, 4.0]
child_1, _ = arithmetic_crossover(parent_a, parent_b, rng)
assert all(min(x, y) <= c <= max(x, y) for x, y, c in zip(parent_a, parent_b, child_1))
mutated = gaussian_mutation([0.5] * 3, 1.0, 5.0, 0.0, 3.0, rng)
assert all(0.0 <= x <= 3.0 for x in mutated)
print("OK 6: crossover ve mutasyon sınırlar içinde")

# 7. Sahte (hızlı) bir problemde GA'nın yakınsadığını ve elitizmin en iyi fitness'ı koruduğunu doğrula.
toy_fitness = lambda w: (w[0] - 1) ** 2 + w[1] ** 2 + w[2] ** 2
_, best_fit, history, _ = run_ga(
    toy_fitness, lambda r: [r.uniform(0, 3) for _ in range(3)], 3, pop_size=20, generations=20, seed=3
)
best_per_gen = [entry[1] for entry in history]
assert best_fit < 0.1 and all(best_per_gen[i + 1] <= best_per_gen[i] for i in range(len(best_per_gen) - 1))
print(f"OK 7: GA sahte problemde çözüme yaklaştı, elitizm çalışıyor ({best_per_gen[0]:.3f} -> {best_fit:.4f})")

# 8. Aynı girdiyle fitness her zaman aynı sonucu vermeli (deterministik).
fit_1 = fitness([1, 0, 0], train_instances[:20])
assert fit_1 == fitness([1, 0, 0], train_instances[:20]) and fit_1 > 0
print("OK 8: fitness tekrarlanabilir (aynı girdi, aynı sonuç)")
print("HEPSİ GEÇTİ")
