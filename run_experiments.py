"""run_experiments.py - Tüm yöntemleri test.json (200 tahta) üzerinde değerlendirir ve
TAHTA BAŞINA bir satır olacak şekilde results.csv yazar (plots.py ve stats.py bunu okur).

Sütunlar:  method, seed, board_id, solved, cost, nodes, time, optimal
  solved / optimal : True/False   (optimal = evaluate'in döndürdüğü bool: cost == gerçek optimal)
  cost             : çözülemediyse boş
  nodes            : çözülemeyen tahtada limit kadar (5000, UCS için 200000)
  board_id         : tahtanın data/test.json içindeki sırası (0-199)
  seed             : baseline'larda 0 (deterministik)

Yöntem adları: UCS, A*+Manhattan, A*+linear_conflict, GA, GA_constrained, Random
GP: Kişi 3'ün sonuc_esit_3ozellik/best_gp_seed*.json ağaçları (5 seed).

GA, GA_constrained ve Random: results_main.csv'deki en iyi ağırlıklar (her seed için) test.json'da
tahta tahta yeniden değerlendirilir. Ağırlıklar CSV'ye 4 basamakla yazıldığı için ortalama düğüm,
results_main.csv'deki değerden en fazla ~0,04 sapabilir; script bunu kontrol edip yazdırır.

Kullanım:
    python run_experiments.py               # UCS dahil (UCS yaklaşık 2-3 dk sürer)
    python run_experiments.py --skip-ucs    # hızlı deneme
"""
import argparse
import csv
import time

from evaluate import evaluate
from fitness import make_h
from heuristics import zero, manhattan, linear_conflict
from make_data import load_instances
import gp_tree
from gp import load_tree
from features import FEATURE_NAMES

# (ad, sezgisel, düğüm limiti) - limitler README Bölüm 7-8'e göre
BASELINES = [
    ("UCS", zero, 200000),
    ("A*+Manhattan", manhattan, 5000),
    ("A*+linear_conflict", linear_conflict, 5000),
]
# results_main.csv'deki yöntem adı -> çıktıdaki ad
EVOLVED = {"ga_unconstrained": "GA", "ga_constrained": "GA_constrained", "random_search": "Random"}
NODE_LIMIT = 5000
HEAD = ["method", "seed", "board_id", "solved", "cost", "nodes", "time", "optimal"]


def board_rows(method, seed, results):
    return [[method, seed, i, bool(r["solved"]), "" if r["cost"] is None else r["cost"],
             r["nodes"], r["time"], bool(r["optimal"])] for i, r in enumerate(results)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ucs", action="store_true", help="UCS'yi atla (yavaş)")
    ap.add_argument("--main", default="results_main.csv", help="K2'nin seed başına sonuç dosyası")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()

    test = load_instances("data/test.json")
    rows = []

    for name, h, limit in BASELINES:
        if a.skip_ucs and name == "UCS":
            continue
        t0 = time.time()
        res = evaluate(h, test, node_limit=limit)
        rows += board_rows(name, 0, res)
        print(f"{name:20s} limit={limit:<7d} ort. düğüm={sum(r['nodes'] for r in res) / len(res):9.1f} "
              f"({time.time() - t0:.0f} sn)", flush=True)

    with open(a.main, newline="", encoding="utf-8") as fh:
        main_rows = list(csv.DictReader(fh))
    for r in main_rows:
        name = EVOLVED.get(r["method"])
        if name is None:
            continue
        w = [float(x) for x in r["weights"].split(";")]
        res = evaluate(make_h(w), test, node_limit=NODE_LIMIT)
        seed = int(r["seed"])
        rows += board_rows(name, seed, res)
        mean_nodes = sum(x["nodes"] for x in res) / len(res)
        fark = abs(mean_nodes - float(r["test_mean_nodes"]))
        print(f"{name:20s} seed={seed} ort. düğüm={mean_nodes:9.1f} (results_main.csv: "
              f"{float(r['test_mean_nodes']):.1f}, fark {fark:.3f}){'  <-- KONTROL ET' if fark > 1 else ''}",
              flush=True)

    # GP: Kişi 3'ün eşit bütçeli 3 özellikli koşusundaki en iyi ağaçlar (her seed için)
    gp_tree.use_features(FEATURE_NAMES)
    for seed in range(5):
        tree = load_tree(f"sonuc_esit_3ozellik/best_gp_seed{seed}.json")
        res = evaluate(tree, test, node_limit=NODE_LIMIT)
        rows += board_rows("GP", seed, res)
        print(f"GP                   seed={seed} ort. düğüm={sum(x['nodes'] for x in res) / len(res):9.1f}", flush=True)

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(HEAD)
        wr.writerows(rows)
    print(f"{a.out} yazıldı ({len(rows)} satır)")


if __name__ == "__main__":
    main()