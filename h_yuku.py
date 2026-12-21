"""Sezgisel fonksiyonların tek çağrılık hesaplama maliyeti (mikrosaniye / h(state)).

Aynı makinede, aynı 20.000 rastgele durum üzerinde her sezgisel için h(state) süresi ölçülür.
Çıktı rapor 5.2 / 7 için: düğüm başına h maliyeti.
Kullanım:  python h_yuku.py
"""
import random, time, statistics
from features import manhattan, features, FEATURE_NAMES
from heuristics import linear_conflict
import gp_tree
from gp import load_tree

N, REPEAT = 20000, 5
rng = random.Random(0)
states = []
for _ in range(N):
    p = list(range(9)); rng.shuffle(p); states.append(tuple(p))

def olc(h, clear=False):
    """h'yi N durumda zamanla; REPEAT tekrarın medyanını µs/çağrı olarak döndür."""
    sonuc = []
    for _ in range(REPEAT):
        if clear:
            gp_tree.feature_values.cache_clear()   # GP'nin özellik önbelleğini kapat: adil ölçüm
        t0 = time.perf_counter()
        for s in states:
            h(s)
        sonuc.append((time.perf_counter() - t0) / N * 1e6)
    return statistics.median(sonuc)

w = (1.6770, 0.6160, 0.3120)   # kısıtsız GA ortalama ağırlıkları (results_main.csv)
wc = (0.8118, 0.1247, 0.0635)  # kısıtlı GA ortalama ağırlıkları
def agirlikli(w):
    def h(s):
        m, mi, b = features(s)
        return w[0]*m + w[1]*mi + w[2]*b
    return h

print(f"{'Sezgisel':28s} µs/çağrı")
for ad, h in [("Manhattan", manhattan), ("Linear Conflict", linear_conflict),
              ("GA (kısıtlı, 3 özellik)", agirlikli(wc)), ("GA (kısıtsız, 3 özellik)", agirlikli(w))]:
    print(f"{ad:28s} {olc(h):6.2f}")

gp_tree.use_features(FEATURE_NAMES)
for seed in range(5):
    t = load_tree(f"sonuc_esit_3ozellik/best_gp_seed{seed}.json")
    print(f"{'GP seed ' + str(seed) + ': ' + str(t):28s} {olc(t, clear=True):6.2f}")