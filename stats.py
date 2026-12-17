"""
stats.py - Deney sonuçları için istatistik, tablo ve grafik fonksiyonları.

Okuduğu dosyalar (read_results hepsini tanır):
  results.csv           : TAHTA BAŞINA satır (run_experiments.py çıktısı)
                          method, seed, board_id, solved, cost, nodes, time, optimal
  results_main.csv      : (yöntem, seed) başına özet (K2'nin run_k2.py çıktısı)

Tanımlar README Bölüm 8 ile aynıdır:
  ortalama düğüm : TÜM tahtalar üzerinden (çözülemeyen tahtada nodes = limit)
  çözülen oranı  : çözülen / tahta sayısı
  optimal oranı  : ÇÖZÜLENLER İÇİNDE cost == optimal olanların oranı (test_optimal_among_solved)
                   (CSV'deki test_optimal_ratio tüm tahtalar üzerindedir; ikisi karıştırılmasın)

İstatistik: ± değerleri seed'ler arası örnek standart sapmadır (n-1), güven aralığı t dağılımıyla %95.
Deterministik yöntemlerde (UCS, A*+...) tek seed olduğu için std ve güven aralığı yazılmaz.

Komutlar:
  python stats.py report results.csv   # results_summary.csv yazar ve tabloyu basar
  python stats.py plot results.csv     # figures/main_comparison.png yazar
  python stats.py ablation ablation_k2.csv   # ablation_summary.csv yazar (yalnızca doğrulama kümesi)
"""

import numpy as np
import pandas as pd
from scipy import stats as st

DEFAULT_METRICS = ["cost", "nodes", "time"]


def load_results(path):
    """CSV'yi okur, optimal sütununu 0/1 sayıya çevirir."""
    df = pd.read_csv(path)
    if "optimal" in df.columns:
        df["optimal"] = df["optimal"].astype(float)
    return df


def mean_std_ci(values, confidence=0.95):
    """
    Bir değer dizisi için ortalama, örnek std (n-1) ve güven aralığı döner.
    Güven aralığı t dağılımıyla hesaplanır (az tekrar için normal'den doğru).

    Returns: dict(n, mean, std, ci_low, ci_high)
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, std=np.nan, ci_low=np.nan, ci_high=np.nan)

    mean = x.mean()
    if n == 1:
        return dict(n=1, mean=mean, std=np.nan, ci_low=np.nan, ci_high=np.nan)

    std = x.std(ddof=1)
    sem = std / np.sqrt(n)
    t_crit = st.t.ppf((1 + confidence) / 2, df=n - 1)
    return dict(
        n=n,
        mean=mean,
        std=std,
        ci_low=mean - t_crit * sem,
        ci_high=mean + t_crit * sem,
    )


def summarize(df, group_col="method", metrics=None, per_seed=True, confidence=0.95):
    """
    Her yöntem için her metriğin ortalama, std ve güven aralığını hesaplar.

    per_seed=True : önce her (yöntem, seed) için tahtalar üzerinden ortalama alınır,
                    istatistik seed'ler arasında hesaplanır (önerilen).
    per_seed=False: tüm satırlar bağımsız kabul edilir (tek koşulu yöntemler için,
                    örneğin UCS / A* + Manhattan deterministik).

    Returns: uzun formatta DataFrame (method, metric, n, mean, std, ci_low, ci_high)
    """
    metrics = metrics or [m for m in DEFAULT_METRICS if m in df.columns]
    if "optimal" in df.columns and "optimal" not in metrics:
        metrics = metrics + ["optimal"]

    rows = []
    for method, g in df.groupby(group_col):
        if per_seed and "seed" in g.columns:
            g = g.groupby("seed")[metrics].mean().reset_index()
        for m in metrics:
            res = mean_std_ci(g[m], confidence)
            rows.append(dict(method=method, metric=m, **res))
    return pd.DataFrame(rows)


def summary_table(df, metric, **kwargs):
    """Tek bir metrik için raporda kullanılacak 'ortalama ± std [CI]' tablosu."""
    s = summarize(df, **kwargs)
    s = s[s["metric"] == metric].copy()
    s["sonuç"] = s.apply(
        lambda r: f"{r['mean']:.2f} ± {r['std']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]"
        if not np.isnan(r["std"])
        else f"{r['mean']:.2f}",
        axis=1,
    )
    return s[["method", "n", "sonuç"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ekibin gerçek çıktı biçimi: results_main.csv (her satır = bir yöntemin bir seed'i)
# Satırlar zaten seed başına özetlenmiş olduğu için doğrudan seed'ler arasında CI alınır.
# ---------------------------------------------------------------------------
SEED_METRICS = ["test_mean_nodes", "test_solved_ratio", "test_optimal_ratio"]


# run_experiments.py'nin tahta başına çıktısındaki yöntem adları -> bu dosyadaki iç adlar
BOARD_METHOD_KEYS = {
    "UCS": "ucs",
    "A*+Manhattan": "astar_manhattan",
    "A*+linear_conflict": "astar_linear_conflict",
    "GA": "ga_unconstrained",
    "GA_constrained": "ga_constrained",
    "GP": "gp",
    "Random": "random_search",
}


def boards_to_seed_table(df):
    """Tahta başına CSV (method, seed, board_id, solved, cost, nodes, time, optimal) ->
    (yöntem, seed) başına özet. Tanımlar README Bölüm 8 ile aynı:
    ortalama düğüm TÜM tahtalar üzerinden (çözülemeyende nodes = limit); çözülen oranı = çözülen / tahta sayısı;
    test_optimal_ratio tüm tahtalar üzerinden (çözülenler içindeki oran load_seed_table'da türetilir)."""
    g = df.groupby(["method", "seed"])
    out = g.agg(test_mean_nodes=("nodes", "mean"),
                test_solved_ratio=("solved", "mean"),
                test_optimal_ratio=("optimal", "mean"),
                test_mean_time=("time", "mean")).reset_index()
    out["method"] = out["method"].map(lambda m: BOARD_METHOD_KEYS.get(m, m))
    return out


def read_results(path):
    """results.csv (tahta başına) veya results_main.csv / results_baselines.csv (seed başına) okur."""
    df = pd.read_csv(path)
    if "board_id" in df.columns:
        df = boards_to_seed_table(df)
    return df


def load_seed_table(path):
    """results_main.csv'yi okur ve README'deki tanıma göre 'çözülenler içinde optimal oranı'nı ekler.

    Not: fitness.summarize optimal oranını TÜM tahtalar üzerinden verir (çözülemeyen = optimal değil),
    baselines.py ise ÇÖZÜLENLER içinde verir. İkisi karıştırılmasın diye burada ikisi de ayrı sütundur:
      test_optimal_ratio            : tüm tahtalar üzerinden (CSV'deki değer)
      test_optimal_among_solved     : optimal / çözülen (README ve baseline tablosundaki tanım)
    """
    return _add_among_solved(read_results(path))


def _add_among_solved(df):
    for split in ("val", "test"):
        opt, sol = f"{split}_optimal_ratio", f"{split}_solved_ratio"
        if opt in df.columns and sol in df.columns:
            df[f"{split}_optimal_among_solved"] = np.where(df[sol] > 0, df[opt] / df[sol], np.nan)
    return df


def summarize_seed_table(df, metrics=None, group_col="method", confidence=0.95):
    """Her yöntem için seed'ler arasında ortalama, std ve güven aralığı (uzun format)."""
    metrics = metrics or [m for m in SEED_METRICS if m in df.columns]
    rows = []
    for method, g in df.groupby(group_col):
        for m in metrics:
            rows.append(dict(method=method, metric=m, **mean_std_ci(g[m], confidence)))
    return pd.DataFrame(rows)


def wide_table(summary, digits=3):
    """summarize_seed_table çıktısını rapor tablosuna çevirir: satır = yöntem, sütun = metrik."""
    s = summary.copy()
    s["sonuç"] = s.apply(
        lambda r: f"{r['mean']:.{digits}f} ± {r['std']:.{digits}f}" if not np.isnan(r["std"]) else f"{r['mean']:.{digits}f}",
        axis=1,
    )
    return s.pivot(index="method", columns="metric", values="sonuç")


METHOD_LABELS = {
    "ucs": "UCS",
    "astar_manhattan": "A*+Manhattan",
    "astar_linear_conflict": "A*+Linear Conflict",
    "random_search": "Rastgele arama",
    "ga_unconstrained": "Kısıtsız GA",
    "ga_constrained": "Kısıtlı GA",
    "gp": "GP",
}


def report_table(csv_paths, out_path="results_summary.csv"):
    """Birden fazla sonuç CSV'sini (results_main.csv, results_baselines.csv, ...) birleştirir ve
    rapordaki ana karşılaştırma tablosunu üretir (test kümesi, seed'ler arası ortalama ± std).

    Sütunlar: Yöntem, Seed sayısı, Ort. düğüm, Çözülen oranı, Optimal oranı (çözülenler içinde).
    Deterministik yöntemlerde (tek koşu) std yazılmaz.
    """
    df = _add_among_solved(pd.concat([read_results(p) for p in csv_paths], ignore_index=True))
    metrics = ["test_mean_nodes", "test_solved_ratio", "test_optimal_among_solved"]
    summary = summarize_seed_table(df, metrics)
    wide = wide_table(summary)[metrics]
    n = summary.groupby("method")["n"].max()
    wide.insert(0, "Seed sayısı", n)
    wide.columns = ["Seed sayısı", "Ort. düğüm", "Çözülen oranı", "Optimal oranı (çözülenler içinde)"]
    order = [m for m in METHOD_LABELS if m in wide.index] + [m for m in wide.index if m not in METHOD_LABELS]
    wide = wide.loc[order]
    wide.index = [METHOD_LABELS.get(m, m) for m in wide.index]
    wide.index.name = "Yöntem"
    if out_path:
        wide.to_csv(out_path, encoding="utf-8-sig")   # Excel'de Türkçe karakterler bozulmasın
    return wide


ABLATION_LABELS = {
    "hepsi": "Tüm özellikler",
    "manhattan_yok": "Manhattan çıkarıldı",
    "misplaced_yok": "Misplaced çıkarıldı",
    "blank_yok": "Blank çıkarıldı",
}


def ablation_table(path, out_path="ablation_summary.csv"):
    """ablation_k2.csv -> özellik çıkarma tablosu. DİKKAT: bu dosyada yalnızca DOĞRULAMA (val) sonuçları var.
    Optimal oranı çözülenler içinde verilir (val_optimal_ratio / val_solved_ratio).
    Sütunlar: Yapılandırma, Yöntem, Seed sayısı, Ort. düğüm (val), Çözülen oranı, Optimal oranı (çözülenler içinde),
    Admissible (kaç seed'de admissible)."""
    df = pd.read_csv(path)
    df["opt_solved"] = np.where(df["val_solved_ratio"] > 0, df["val_optimal_ratio"] / df["val_solved_ratio"], np.nan)
    df["adm"] = df["admissible_on_val"].astype(str).str.lower().eq("true")

    def fmt(g, col):
        r = mean_std_ci(g[col])
        return f"{r['mean']:.3f} ± {r['std']:.3f}" if r["n"] > 1 else f"{r['mean']:.3f}"

    rows = []
    for (cfg, method), g in df.groupby(["config", "method"], sort=False):
        rows.append({
            "Yapılandırma": ABLATION_LABELS.get(cfg, cfg),
            "Yöntem": METHOD_LABELS.get(method, method),
            "Seed sayısı": len(g),
            "Ort. düğüm (val)": fmt(g, "val_mean_nodes"),
            "Çözülen oranı": fmt(g, "val_solved_ratio"),
            "Optimal oranı (çözülenler içinde)": fmt(g, "opt_solved"),
            "Admissible": f"{int(g['adm'].sum())}/{len(g)}",
        })
    out = pd.DataFrame(rows)
    if out_path:
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out


def plot_main(csv_paths, out_path="figures/main_comparison.png"):
    """Ana karşılaştırma şekli (test kümesi).
    Sol: ortalama düğüm sayısı (log eksen; GA/rastgele aramada seed'ler arası %95 güven aralığı).
    Sağ: çözülen oranı ve optimal oranı (çözülenler içinde)."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = _add_among_solved(pd.concat([read_results(p) for p in csv_paths], ignore_index=True))
    metrics = ["test_mean_nodes", "test_solved_ratio", "test_optimal_among_solved"]
    sm = summarize_seed_table(df, metrics)
    order = [m for m in METHOD_LABELS if m in set(sm["method"])]
    labels = [METHOD_LABELS[m] for m in order]

    def get(metric):
        t = sm[sm["metric"] == metric].set_index("method").loc[order]
        return t

    nodes = get("test_mean_nodes")
    has_ci = nodes["ci_low"].notna().to_numpy()            # deterministik baseline'larda hata çubuğu çizilmez

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(order))
    a1.bar(x, nodes["mean"], color="#4C72B0")
    a1.errorbar(x[has_ci], nodes["mean"].to_numpy()[has_ci],
                yerr=np.vstack([(nodes["mean"] - nodes["ci_low"]).to_numpy()[has_ci],
                                (nodes["ci_high"] - nodes["mean"]).to_numpy()[has_ci]]),
                fmt="none", ecolor="black", capsize=4)
    a1.set_yscale("log")
    a1.set_xticks(x)
    a1.set_xticklabels(labels, rotation=30, ha="right")
    a1.set_ylabel("Ortalama düğüm sayısı (log)")
    a1.set_title("Test kümesi: arama maliyeti")
    tops = nodes["ci_high"].fillna(nodes["mean"])          # etiket hata çubuğunun üstüne konur
    for xi, v, top in zip(x, nodes["mean"], tops):
        a1.text(xi, top * 1.12, f"{v:,.0f}".replace(",", "."), ha="center", fontsize=8)
    a1.set_ylim(top=nodes["mean"].max() * 2.2)

    w = 0.38
    solved, opt = get("test_solved_ratio"), get("test_optimal_among_solved")
    a2.bar(x - w / 2, solved["mean"], w, label="Çözülen oranı", color="#55A868")
    a2.bar(x + w / 2, opt["mean"], w, label="Optimal oranı (çözülenler içinde)", color="#C44E52")
    a2.set_ylim(0, 1.3)
    a2.set_xticks(x)
    a2.set_xticklabels(labels, rotation=30, ha="right")
    a2.set_title("Test kümesi: çözüm kalitesi")
    a2.legend(loc="upper center", ncol=2, fontsize=8)

    fig.suptitle("Yöntem karşılaştırması (hata çubukları: seed'ler arası %95 güven aralığı)", fontsize=10)
    fig.tight_layout()
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "ablation":
        print(ablation_table(sys.argv[2]).to_string(index=False))
        print("\nablation_summary.csv yazıldı")
        sys.exit(0)

    if len(sys.argv) > 2 and sys.argv[1] == "plot":
        print(plot_main(sys.argv[2:]), "yazıldı")
        sys.exit(0)

    if len(sys.argv) > 2 and sys.argv[1] == "report":
        print(report_table(sys.argv[2:]).to_string())
        print("\nresults_summary.csv yazıldı")
        sys.exit(0)

    # Sahte veriyle hızlı deneme: python stats.py
    rng = np.random.default_rng(0)
    rows = []
    for method, base in [("astar_manhattan", 900), ("ga", 700), ("gp", 650)]:
        for seed in range(5):
            for board in range(20):
                rows.append(
                    dict(
                        method=method,
                        seed=seed,
                        board_id=board,
                        cost=20 + rng.integers(0, 3),
                        nodes=max(1, rng.normal(base, 150)),
                        time=abs(rng.normal(0.05, 0.01)),
                        optimal=rng.random() < 0.8,
                    )
                )
    demo = pd.DataFrame(rows)
    demo["optimal"] = demo["optimal"].astype(float)

    print(summarize(demo).round(3).to_string(index=False))
    print()
    print(summary_table(demo, "nodes").to_string(index=False))