"""
Farklı rastgelelik tohumları ve özellik kümeleriyle
genetik programlama deneylerini çalıştırır.
Sonuçları CSV dosyalarına kaydeder ve bulunan formülleri
Manhattan ve Linear Conflict yöntemleriyle karşılaştırır.
"""

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from evaluate import evaluate                  
from gp import get_data, run_gp, save_tree, summarize
from gp_fitness import TEST_NODE_LIMIT
from gp_tree import use_features
from heuristics import manhattan, linear_conflict   

SEEDS = [0, 1, 2, 3, 4]      # takımın ortak kararı: tüm yöntemler aynı seed'leri kullanır
PARALLEL = True          # True: seed'ler aynı anda çalışır (hızlı). Hata alırsan False yap.

OZ3 = ("manhattan", "misplaced", "blank")                      
OZ5 = ("manhattan", "misplaced", "blank", "conflicts", "out_row_col")        
MODLAR = {
    "esit": {"budget": 144, "pop": 16, "boards": 100,
             "deneyler": {"sonuc_esit_3ozellik": OZ3, "sonuc_esit_5ozellik": OZ5}},
    "uzun": {"budget": 1800, "pop": 60, "boards": 40,
             "deneyler": {"sonuc_3ozellik": OZ3, "sonuc_5ozellik": OZ5}},
}

RESULT_COLS = ["seed", "expression", "train_fitness", "size",
               "test_solved_rate", "test_mean_expanded", "test_optimal_rate", "test_mean_time_s"]
HISTORY_COLS = ["seed", "gen", "best", "mean", "best_size"]


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def result_row(seed, expr, fit, size, s):
    return {"seed": seed, "expression": expr, "train_fitness": round(fit, 4) if fit is not None else "",
            "size": size,
            "test_solved_rate": round(s["çözülen_oran"], 4),
            "test_mean_expanded": round(s["ort_açılan_düğüm"], 2),
            "test_optimal_rate": round(s["optimal_oran"], 4),
            "test_mean_time_s": round(s["ort_süre_sn"], 5)}


def train_one_seed(job):
    """Tek bir seed için tüm evrimi çalıştırır ve test sonucunu ölçer.
    (Ayrı bir fonksiyon, çünkü paralel modda her seed ayrı bir süreçte çalışıyor.)"""
    seed, ozellikler, cfg = job
    t0 = time.time()
    use_features(ozellikler)     
    train, test = get_data()
    best, fit, hist = run_gp(seed, cfg["budget"], train[:cfg["boards"]], verbose=False, pop_size=cfg["pop"])
    s = summarize(evaluate(best, test, TEST_NODE_LIMIT)) 
    return {"seed": seed, "best": best, "fit": fit, "hist": hist, "s": s, "sure": time.time() - t0}


def run_experiment(klasor, ozellikler, cfg):
    os.makedirs(klasor, exist_ok=True)
    print(f"\n=== {klasor}: özellikler = {ozellikler} ===", flush=True)
    jobs = [(seed, ozellikler, cfg) for seed in SEEDS]
    done = {}

    def kaydet(r):
        """Biten bir seed'in dosyalarını yazar (her seed'den sonra, yarıda kesilirse kayıp olmasın)."""
        done[r["seed"]] = r
        save_tree(os.path.join(klasor, f"best_gp_seed{r['seed']}.json"), r["best"], r["fit"], r["seed"])
        sirali = [done[k] for k in sorted(done)]
        write_csv(os.path.join(klasor, "gp_results.csv"), RESULT_COLS,
                  [result_row(x["seed"], str(x["best"]), x["fit"], x["best"].size(), x["s"]) for x in sirali])
        write_csv(os.path.join(klasor, "gp_history.csv"), HISTORY_COLS,
                  [{"seed": x["seed"], **h} for x in sirali for h in x["hist"]])
        s = r["s"]
        print(f"seed {r['seed']} bitti ({r['sure']:.0f} sn): {r['best']}", flush=True)
        print(f"   test: ort. düğüm {s['ort_açılan_düğüm']:.1f}, çözülen {s['çözülen_oran']:.2f}, "
              f"optimal oran {s['optimal_oran']:.2f}", flush=True)

    if PARALLEL and len(jobs) > 1:
        workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))  
        print(f"{workers} süreç paralel çalışıyor...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(train_one_seed, j) for j in jobs]):
                kaydet(fut.result())
    else:
        for j in jobs:
            kaydet(train_one_seed(j))

   
    _, test = get_data()
    sirali = [done[k] for k in sorted(done)]
    rows = [result_row(x["seed"], str(x["best"]), x["fit"], x["best"].size(), x["s"]) for x in sirali]
    for isim, h in (("baseline_manhattan", manhattan), ("baseline_linear_conflict", linear_conflict)):
        base = summarize(evaluate(h, test, TEST_NODE_LIMIT))
        rows.append(result_row(isim, isim.replace("baseline_", ""), None, 1, base))
        print(f"{isim}: ort. düğüm {base['ort_açılan_düğüm']:.1f}, çözülen {base['çözülen_oran']:.2f}, "
              f"optimal oran {base['optimal_oran']:.2f}", flush=True)
    write_csv(os.path.join(klasor, "gp_results.csv"), RESULT_COLS, rows)


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else "esit"
    if mod not in MODLAR:
        raise SystemExit(f"Bilinmeyen mod '{mod}'. Kullanım: python run_seeds.py esit   veya   python run_seeds.py uzun")
    cfg = MODLAR[mod]
    print(f"MOD: {mod} | bütçe {cfg['budget']} (= {cfg['pop']} birey x {cfg['budget'] // cfg['pop']} tur) "
          f"| fitness tahtası {cfg['boards']} | seed'ler {SEEDS}", flush=True)
    for klasor, ozellikler in cfg["deneyler"].items():
        run_experiment(klasor, ozellikler, cfg)
    print(f"\nBitti. Grafikler için: python plot_results.py {mod}")