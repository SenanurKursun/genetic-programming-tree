# GA ve rastgele aramanın bulduğu sezgiselleri (results_main.csv) 181.440 çözülebilir
# durumun tamamında kontrol eder: h(state) <= optimal maliyet mi?
# GA sezgiseli, özelliklerin (manhattan, misplaced, blank) ağırlıklı toplamıdır.
# Beklenti: kısıtlı GA her seed'de 0 ihlal, kısıtsız GA ve rastgele arama ihlalli
import csv
from features import features
from check_admissible import load_costs, check_admissible


def make_h(weights):
    # GA sezgiseli: özellik vektörünün ağırlıklı toplamı
    return lambda state: sum(w * f for w, f in zip(weights, features(state)))


costs = load_costs()
with open("results_main.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        # Ana karşılaştırma yalnızca 3 özellikli koşular
        if row["features"] != "manhattan;misplaced;blank":
            continue
        weights = [float(x) for x in row["weights"].split(";")]
        v, worst, _ = check_admissible(make_h(weights), costs)
        durum = "ADMISSIBLE" if v == 0 else "ADMISSIBLE DEĞİL"
        print(f"{row['method']:17s} seed {row['seed']} {durum} | ihlal: {v}/{len(costs)} | en büyük aşım: {worst:.2f}")