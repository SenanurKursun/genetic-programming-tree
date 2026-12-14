"""Ablation: (1) kısıtlı vs kısıtsız GA, (2) bir özelliği çıkarınca ne olur?
Çıktı: ablation_k2.csv   Kullanım:  python ablation_k2.py --pop 12 --gens 5 --train-n 40 --seeds 0 1 2
"""
import argparse, csv, time
from make_data import load_instances
from features import FEATURE_NAMES
from run_k2 import run_method, evaluate_row, CSV_HEAD

CONFIGS = {"hepsi": (0, 1, 2), "manhattan_yok": (1, 2), "misplaced_yok": (0, 2), "blank_yok": (0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--train-n", type=int, default=40)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="ablation_k2.csv")
    a = ap.parse_args()
    train = load_instances("data/train.json")[:a.train_n]
    val = load_instances("data/val.json")
    rows = []
    for cfg, idx in CONFIGS.items():
        for seed in a.seeds:
            for name in ("ga_unconstrained", "ga_constrained"):
                t0 = time.time()
                w, f, _ = run_method(name, seed, train, idx, a.pop, a.gens)
                row = evaluate_row(name, seed, w, f, idx, val, None)
                rows.append([cfg] + row)
                print(f"{cfg:14s} {name:17s} seed={seed} w={[round(x, 3) for x in w]} "
                      f"val_nodes={row[5]:.0f} opt={row[7]:.2f} adm={row[9]} ({time.time() - t0:.0f}s)", flush=True)
        with open(a.out, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["config"] + CSV_HEAD); wr.writerows(rows)
    print(a.out, "yazıldı")


if __name__ == "__main__":
    main()
