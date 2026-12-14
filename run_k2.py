"""Kişi 2 ana çalıştırıcı: kısıtsız GA, kısıtlı GA, rastgele arama (EŞİT fitness bütçesi).
Çıktılar: results_k2.csv (özet), history_k2.csv (nesil nesil yakınsama)

Hızlı deneme :  python run_k2.py --pop 8 --gens 3 --train-n 20 --seeds 0
Asıl koşu    :  python run_k2.py --pop 20 --gens 10 --seeds 0 1 2 3 4
Test kümesi sadece EN SON, bir kez:  ... --test
"""
import argparse, csv, time
from make_data import load_instances
from features import FEATURE_NAMES
from fitness import fitness, summarize, is_admissible
from ga import run_ga
from ga_constrained import run_constrained_ga
from random_search import random_search

METHODS = ["ga_unconstrained", "ga_constrained", "random_search"]
CSV_HEAD = ["method", "features", "seed", "weights", "train_fitness", "val_mean_nodes", "val_solved_ratio",
            "val_optimal_ratio", "val_mean_time", "admissible_on_val",
            "test_mean_nodes", "test_solved_ratio", "test_optimal_ratio", "test_admissible"]


def run_method(name, seed, train, idx, pop, gens):
    n = len(idx)
    ftr = lambda w: fitness(w, train, idx=idx)
    unc_init = lambda rng: [rng.uniform(0, 3) for _ in range(n)]
    if name == "ga_unconstrained":
        w, f, hist, _ = run_ga(ftr, unc_init, n, pop_size=pop, generations=gens, seed=seed)
    elif name == "ga_constrained":
        w, f, hist, _ = run_constrained_ga(ftr, n, pop_size=pop, generations=gens, seed=seed)
    else:                                         # rastgele arama: GA ile AYNI sayıda fitness çağrısı
        w, f = random_search(ftr, unc_init, pop * (gens + 1), seed=seed)
        hist = []
    return w, f, hist


def evaluate_row(name, seed, w, f, idx, val, test):
    s = summarize(w, val, idx=idx)
    row = [name, ";".join(FEATURE_NAMES[i] for i in idx), seed, ";".join(f"{x:.4f}" for x in w), f,
           s["mean_nodes"], s["solved_ratio"], s["optimal_ratio"], s["mean_time"], is_admissible(w, val, idx)]
    if test is not None:
        t = summarize(w, test, idx=idx)
        row += [t["mean_nodes"], t["solved_ratio"], t["optimal_ratio"], is_admissible(w, test, idx)]
    else:
        row += ["", "", "", ""]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--train-n", type=int, default=100, help="fitness'ta kullanılacak eğitim tahtası sayısı (<=100)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--idx", type=int, nargs="+", default=[0, 1, 2], help="kullanılacak özellik sırası")
    ap.add_argument("--test", action="store_true", help="test kümesini de değerlendir (sadece en sonda!)")
    ap.add_argument("--out", default="results_k2.csv")
    ap.add_argument("--hist", default="history_k2.csv")
    a = ap.parse_args()

    train = load_instances("data/train.json")[:a.train_n]
    val = load_instances("data/val.json")
    test = load_instances("data/test.json") if a.test else None
    idx = tuple(a.idx)

    rows, hist_rows = [], []
    for seed in a.seeds:
        for name in METHODS:
            t0 = time.time()
            w, f, hist = run_method(name, seed, train, idx, a.pop, a.gens)
            hist_rows += [[name, seed, g, b, m] for g, b, m in hist]
            row = evaluate_row(name, seed, w, f, idx, val, test)
            rows.append(row)
            print(f"{name:17s} seed={seed} w={[round(x, 3) for x in w]} train_fit={f:.0f} "
                  f"val_nodes={row[5]:.0f} opt={row[7]:.2f} adm={row[9]} ({time.time() - t0:.0f}s)", flush=True)
        with open(a.out, "w", newline="") as fh:       # her seed sonunda yaz: yarıda kesilirse emek kaybolmaz
            wr = csv.writer(fh); wr.writerow(CSV_HEAD); wr.writerows(rows)
        with open(a.hist, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["method", "seed", "generation", "best_fitness", "mean_fitness"])
            wr.writerows(hist_rows)
    print(f"{a.out} ve {a.hist} yazıldı")


if __name__ == "__main__":
    main()
