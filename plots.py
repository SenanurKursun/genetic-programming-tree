# Deney sonuçlarını (CSV) okuyup yöntemleri karşılaştıran grafikler çizer
import csv
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG_DIR = Path("figures")
COLUMNS = ["method", "seed", "board_id", "solved", "cost", "nodes", "time", "optimal"]


def load_results(path):
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV'de eksik sütunlar: {missing}")
    df["solved"] = df["solved"].astype(bool)
    df["optimal"] = df["optimal"].astype(bool)
    return df


def summarize_per_seed(df):
    rows = []
    for (method, seed), g in df.groupby(["method", "seed"], sort=False):    # Verileri kullanılan yöntem ve seed değerine göre gruplandırır
        solved = g[g["solved"]]    # Yalnızca başarıyla çözülen tahtaları seçer
        rows.append({
            "method": method,
            "seed": seed,
            "avg_nodes": g["nodes"].mean(),     # Tahtaları çözmek için ziyaret edilen ortalama düğüm sayısı
            "solved_rate": g["solved"].mean(),  # Başarıyla çözülen tahta oranı
            "optimal_rate": solved["optimal"].mean() if len(solved) else 0.0,  # Çözülen tahtalar arasındaki optimal çözüm oranı
        })
    return pd.DataFrame(rows)


def aggregate(per_seed):
    metrics = ["avg_nodes", "solved_rate", "optimal_rate"]  # Yöntemleri karşılaştırmak için kullanılacak performans ölçütleri
    grouped = per_seed.groupby("method", sort=False)[metrics]
    return grouped.mean(), grouped.std().fillna(0.0)


def plot_metric(mean, std, metric, ylabel, title, filename, log=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(mean.index, mean[metric], yerr=std[metric], capsize=4)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log:
        ax.set_yscale("log")   # Değerler arasındaki fark çok büyükse logaritmik ölçek kullanır
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)

# history_main.csv'den nesil bazlı yakınsama grafiği çizer.
# Her yöntem kendi panelinde, kendi y ekseniyle çizilir: yöntemlerin fitness ölçekleri
# çok farklı olduğundan ortak eksende biri düz görünüyor.
# Çizgi: en iyi fitness'ın seed'ler arası ortalaması, gölge: std. Düşük = iyi
def plot_convergence(history_path, filename="convergence.png"):
    df = pd.read_csv(history_path)
    needed = ["method", "seed", "generation", "best_fitness"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"history CSV'de eksik sütunlar: {missing}")

    methods = list(df["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.5), squeeze=False)
    for ax, method in zip(axes[0], methods):
        g = df[df["method"] == method]
        # Aynı nesildeki seed'lerin ortalaması ve std'si
        s = g.groupby("generation")["best_fitness"].agg(["mean", "std"]).fillna(0.0)
        ax.plot(s.index, s["mean"], marker="o")
        ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.2)
        ax.set_title(method)
        ax.set_xlabel("Nesil (0 = ilk popülasyon)")
        ax.set_ylabel("En iyi fitness (düşük = iyi)")
    fig.suptitle("GA yakınsaması (seed ortalaması ± std)")
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)

def make_all(csv_path):
    df = load_results(csv_path)  # CSV dosyasındaki deney sonuçlarını yükler
    mean, std = aggregate(summarize_per_seed(df))
    # 1. Grafik: Yöntemlerin ortalama düğüm sayılarını karşılaştırır
    plot_metric(mean, std, "avg_nodes", "Ortalama düğüm (log)",  
                "Ortalama düğüm sayısı", "nodes.png", log=True)
    # 2. Grafik: Yöntemlerin tahtaları çözme başarı oranlarını karşılaştırır
    plot_metric(mean, std, "solved_rate", "Çözülen oranı",
                "Çözülen tahta oranı", "solved.png")
    # 3. Grafik: Çözülen tahtalar içerisindeki optimal çözüm oranlarını karşılaştırır
    plot_metric(mean, std, "optimal_rate", "Optimal oranı",
                "Çözülenler içinde optimal oranı", "optimal.png")
    print(mean.round(3))


def make_mock(path, n_boards=200):
    rng = random.Random(0)
    # Her yöntem için örnek ortalama düğüm sayısı, başarı oranı ve seed değerleri
    profiles = {
        "UCS": (95000, 1.0, [0]),
        "A*+Manhattan": (1500, 0.915, [0]),
        "A*+linear_conflict": (950, 0.975, [0]),
        "GA": (1200, 0.93, range(5)),
        "GP": (1100, 0.94, range(5)),
        "Random": (3000, 0.7, range(5)),
    }
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for method, (avg, rate, seeds) in profiles.items():
            for seed in seeds:
                # Her seed için belirtilen sayıda tahta örneği üretir
                for b in range(n_boards):
                    solved = rng.random() < rate  # Belirlenen başarı oranına göre tahtanın çözülüp çözülmediğini belirler
                    
                    # Çözülen tahtalar için rastgele düğüm sayısı üretir
                    # Çözülemeyen tahtalara 5000 düğüm değeri atanır
                    nodes = int(rng.expovariate(1 / avg)) if solved else 5000
                    opt = solved and rng.random() < 0.95   # Çözülen tahtanın optimal olup olmadığını rastgele belirler
                    cost = rng.randint(10, 25) if solved else ""
                    w.writerow([method, seed, b, solved, cost, nodes,
                                round(rng.random() * 0.1, 4), opt])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--history":
        plot_convergence(sys.argv[2])
        sys.exit(0)
    elif len(sys.argv) > 1 and sys.argv[1] == "--mock":  # Komut satırında --mock parametresi verilmişse örnek veri oluşturur
        FIG_DIR.mkdir(exist_ok=True)
        mock_path = FIG_DIR / "mock_results.csv"
        make_mock(mock_path)  # Sahte deney verilerini üretir
        make_all(mock_path)   # Üretilen örnek verilerle grafikleri oluşturur
    elif len(sys.argv) > 1:
        make_all(sys.argv[1])
    else:
        print("Kullanım: python plots.py results.csv   veya   python plots.py --mock")