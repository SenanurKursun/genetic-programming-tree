"""Kişi 2 Ana Deney Çalıştırıcısı.

Üç yöntemi EŞİT fitness çağrısı bütçesiyle çalıştırır:
  1. ga_unconstrained : Kısıtsız GA (ağırlıklar [0, 3] aralığında serbest)
  2. ga_constrained   : Kısıtlı GA (w_i >= 0 ve sum(w) <= 1 -> her zaman admissible)
  3. random_search    : Rastgele ağırlık araması (GA ile aynı pop * (gens + 1) çağrı)

Çıktılar:
  - results_k2.csv (veya --out): Her (yöntem, seed) için ağırlıklar, val/test metrikleri
  - history_k2.csv (veya --hist): GA yöntemlerinin nesil nesil yakınsama geçmişi

Örnek kullanımlar:
  Hızlı deneme : python3 run_k2.py --pop 6 --gens 2 --train-n 20 --seeds 0
  Ana koşu     : python3 run_k2.py --pop 16 --gens 8 --seeds 0 1 2 3 4 --test --out results_main.csv --hist history_main.csv
"""
import argparse
import csv
import time

from make_data import load_instances
from features import FEATURE_NAMES
from fitness import fitness, summarize, is_admissible
from ga import run_ga
from ga_constrained import run_constrained_ga
from random_search import random_search

METHODS = ["ga_unconstrained", "ga_constrained", "random_search"]
CSV_HEAD = [
    "method", "features", "seed", "weights", "train_fitness",
    "val_mean_nodes", "val_solved_ratio", "val_optimal_ratio", "val_mean_time", "admissible_on_val",
    "test_mean_nodes", "test_solved_ratio", "test_optimal_ratio", "test_admissible",
]


def run_method(method_name, seed, train_instances, feature_indices, pop_size, generations):
    """Seçilen yöntemi verilen eğitim tahtaları ve bütçe (pop_size * (generations + 1)) ile çalıştırır."""
    num_features = len(feature_indices)
    train_fitness_fn = lambda weights: fitness(weights, train_instances, idx=feature_indices)

    # Kısıtsız GA ve rastgele arama başlangıç ağırlıklarını [0, 3] aralığından seçer.
    unconstrained_init = lambda rng: [rng.uniform(0, 3) for _ in range(num_features)]

    if method_name == "ga_unconstrained":
        best_weights, best_fit, history, _ = run_ga(
            train_fitness_fn, unconstrained_init, num_features,
            pop_size=pop_size, generations=generations, seed=seed,
        )
    elif method_name == "ga_constrained":
        best_weights, best_fit, history, _ = run_constrained_ga(
            train_fitness_fn, num_features,
            pop_size=pop_size, generations=generations, seed=seed,
        )
    else:
        # Eşit bütçe: GA (1 ilk popülasyon + `generations` yeni nesil) kadar değerlendirme yapar.
        total_budget = pop_size * (generations + 1)
        best_weights, best_fit = random_search(
            train_fitness_fn, unconstrained_init, total_budget, seed=seed,
        )
        history = []

    return best_weights, best_fit, history


def evaluate_row(method_name, seed, weights, train_fit, feature_indices, val_instances, test_instances):
    """Bulunan en iyi ağırlıkları doğrulama (val) ve istenirse test kümesinde değerlendirip CSV satırı üretir."""
    val_summary = summarize(weights, val_instances, idx=feature_indices)
    feature_label = ";".join(FEATURE_NAMES[i] for i in feature_indices)
    weight_label = ";".join(f"{w:.4f}" for w in weights)

    row = [
        method_name,
        feature_label,
        seed,
        weight_label,
        train_fit,
        val_summary["mean_nodes"],
        val_summary["solved_ratio"],
        val_summary["optimal_ratio"],
        val_summary["mean_time"],
        is_admissible(weights, val_instances, feature_indices),
    ]

    # Test kümesi sadece parametreler sabitlendikten sonra en son aşamada (--test) değerlendirilir.
    if test_instances is not None:
        test_summary = summarize(weights, test_instances, idx=feature_indices)
        row += [
            test_summary["mean_nodes"],
            test_summary["solved_ratio"],
            test_summary["optimal_ratio"],
            is_admissible(weights, test_instances, feature_indices),
        ]
    else:
        row += ["", "", "", ""]

    return row


def main():
    parser = argparse.ArgumentParser(description="Kişi 2 GA, Kısıtlı GA ve Rastgele Arama deneyleri")
    parser.add_argument("--pop", type=int, default=12, help="Popülasyon büyüklüğü")
    parser.add_argument("--gens", type=int, default=5, help="Nesil sayısı")
    parser.add_argument("--train-n", type=int, default=100, help="Fitness'ta kullanılacak eğitim tahtası sayısı (<=100)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Çalıştırılacak seed listesi")
    parser.add_argument("--idx", type=int, nargs="+", default=[0, 1, 2], help="Kullanılacak özellik indeksleri")
    parser.add_argument("--test", action="store_true", help="Test kümesini de değerlendir (sadece en sonda!)")
    parser.add_argument("--out", default="results_k2.csv", help="Özet CSV çıktı yolu")
    parser.add_argument("--hist", default="history_k2.csv", help="Yakınsama geçmişi CSV çıktı yolu")
    args = parser.parse_args()

    train_instances = load_instances("data/train.json")[:args.train_n]
    val_instances = load_instances("data/val.json")
    test_instances = load_instances("data/test.json") if args.test else None
    feature_indices = tuple(args.idx)

    result_rows = []
    history_rows = []

    for seed in args.seeds:
        for method_name in METHODS:
            start_time = time.time()
            best_weights, best_fit, history = run_method(
                method_name, seed, train_instances, feature_indices, args.pop, args.gens
            )
            history_rows += [[method_name, seed, gen, best_f, mean_f] for gen, best_f, mean_f in history]
            row = evaluate_row(method_name, seed, best_weights, best_fit, feature_indices, val_instances, test_instances)
            result_rows.append(row)

            elapsed = time.time() - start_time
            print(
                f"{method_name:17s} seed={seed} w={[round(x, 3) for x in best_weights]} "
                f"train_fit={best_fit:.0f} val_nodes={row[5]:.0f} opt={row[7]:.2f} adm={row[9]} ({elapsed:.0f}s)",
                flush=True,
            )

        # Her seed sonunda diske yaz; uzun koşularda işlem yarıda kesilirse önceki seed'ler kaybolmaz.
        with open(args.out, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(CSV_HEAD)
            writer.writerows(result_rows)

        with open(args.hist, "w", newline="") as hist_file:
            writer = csv.writer(hist_file)
            writer.writerow(["method", "seed", "generation", "best_fitness", "mean_fitness"])
            writer.writerows(history_rows)

    print(f"{args.out} ve {args.hist} yazıldı")


if __name__ == "__main__":
    main()
