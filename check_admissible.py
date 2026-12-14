# Bir sezgiselin admissible olup olmadığını tüm 181.440 çözülebilir durumda kontrol eder.
# Admissible: her durumda h(state) <= gerçek optimal maliyet.
# h parametre olduğu için GA/GP'nin ürettiği sezgiseller de aynı fonksiyonla kontrol edilir.
import json

from heuristics import manhattan, misplaced, zero, linear_conflict

# GA/GP'nin h'si float döner; 3.0000000001 > 3 gibi sahte ihlalleri saymamak için tolerans
EPS = 1e-9


def load_costs(path="data/optimal_costs.json"):
    with open(path) as f:
        raw = json.load(f)
    return {tuple(int(x) for x in k.split(",")): v for k, v in raw.items()}

# Her durumda h ile optimali karşılaştırır.
# "En büyük fark" admissible olanlarda 0 çıkar; boşluğu değil, optimali ne kadar aştığını gösterir
def check_admissible(h, costs):
    violations = 0
    worst = 0.0
    worst_state = None
    for state, opt in costs.items():
        excess = h(state) - opt    # excess > 0 ise h gerçek maliyeti abartıyor, yani admissible değil
        if excess > EPS:
            violations += 1
            if excess > worst:
                worst, worst_state = excess, state
    return violations, worst, worst_state


# 2*manhattan bilerek eklendi: admissible olmadığı bilinen negatif kontrol.
# Hepsi "admissible" çıksaydı kontrol aracına güvenemezdik
if __name__ == "__main__":
    costs = load_costs()
    tests = [
        ("zero", zero),
        ("misplaced", misplaced),
        ("manhattan", manhattan),
        ("linear_conflict", linear_conflict),
        ("2*manhattan", lambda s: 2 * manhattan(s)),
    ]
    for name, h in tests:
        v, worst, ws = check_admissible(h, costs)
        durum = "ADMISSIBLE" if v == 0 else "ADMISSIBLE DEĞİL"   # Tek bir ihlal bile varsa sezgisel admissible değildir
        print(f"{name:16s} {durum} | ihlal: {v}/{len(costs)} | en büyük fark: {worst}")
