"""Özellik Çıkarma (Ablation) Deneyi.

Amaç:
  1. Kısıtlı ve kısıtsız GA'yı aynı ayarlarla karşılaştırmak,
  2. Üç özellikten (manhattan=0, misplaced=1, blank=2) her birini sırayla
     çıkarıp performansın ne kadar düştüğünü/değiştiğini ölçmek.

Not: Ana karşılaştırmadan ayrı, küçük bütçeli ek analizdir (varsayılan: 40 tahta, 12*6=72 çağrı).
Örnek kullanım: python3 ablation_k2.py --pop 12 --gens 5 --train-n 40 --seeds 0 1 2
"""
import argparse
import csv
import time

from make_data import load_instances
from run_k2 import run_method, evaluate_row, CSV_HEAD

# Her konfigürasyonda kullanılacak özellik indeksleri (features.py sırası: 0=manhattan, 1=misplaced, 2=blank)
CONFIGS = {
    "hepsi": (0, 1, 2),
    "manhattan_yok": (1, 2),
    "misplaced_yok": (0, 2),
    "blank_yok": (0, 1),
}


def main():
    parser = argparse.ArgumentParser(description="Kişi 2 özellik çıkarma (ablation) deneyi")
    parser.add_argument("--pop", type=int, default=12, help="Popülasyon büyüklüğü")
    parser.add_argument("--gens", type=int, default=5, help="Nesil sayısı")
    parser.add_argument("--train-n", type=int, default=40, help="Eğitim tahtası sayısı")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seed listesi")
    parser.add_argument("--out", default="ablation_k2.csv", help="Çıktı CSV dosyası")
    args = parser.parse_args()

    train_instances = load_instances("data/train.json")[:args.train_n]
    val_instances = load_instances("data/val.json")
    result_rows = []

    for config_name, feature_indices in CONFIGS.items():
        for seed in args.seeds:
            for method_name in ("ga_unconstrained", "ga_constrained"):
                start_time = time.time()
                best_weights, best_fit, _ = run_method(
                    method_name, seed, train_instances, feature_indices, args.pop, args.gens
                )
                # Ablation ek analiz olduğu için doğrulama (val) kümesinde değerlendirilir, test'e dokunulmaz.
                row = evaluate_row(method_name, seed, best_weights, best_fit, feature_indices, val_instances, None)
                result_rows.append([config_name] + row)

                elapsed = time.time() - start_time
                print(
                    f"{config_name:14s} {method_name:17s} seed={seed} w={[round(x, 3) for x in best_weights]} "
                    f"val_nodes={row[5]:.0f} opt={row[7]:.2f} adm={row[9]} ({elapsed:.0f}s)",
                    flush=True,
                )

        # Her konfigürasyon sonunda ara kayıt alınır.
        with open(args.out, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["config"] + CSV_HEAD)
            writer.writerows(result_rows)

    print(args.out, "yazıldı")


if __name__ == "__main__":
    main()
