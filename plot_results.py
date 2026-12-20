"""
plot_results.py  (Kişi 3 - Görev 29: grafikler)

run_seeds.py'nin ürettiği gp_results.csv ve gp_history.csv dosyalarından 3 grafik çizer.
İki deneyi karşılaştırır:
   "3 özellik"  -> sonuc_3ozellik klasöründeki dosyalar
   "5 özellik"  -> sonuc_5ozellik klasöründeki dosyalar
Klasörlerden biri yoksa sadece olanı çizer.

Çalıştır:   python plot_results.py esit   (ya da uzun)
Gerekirse önce:  pip install matplotlib
Üretilen dosyalar: gp_yakinsama.png, gp_dugum_karsilastirma.png, gp_hiz_dogruluk.png
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")          # pencere açmadan doğrudan dosyaya kaydet
import matplotlib.pyplot as plt

# Mod (komut satırından):  python plot_results.py esit   |   python plot_results.py uzun
#   esit : takımın eşit bütçeli ana karşılaştırması (144 değerlendirme)  -> sonuc_esit_* klasörleri
#   uzun : daha uzun bütçeli ek deney (1800 değerlendirme)               -> sonuc_3ozellik / sonuc_5ozellik
MOD = sys.argv[1] if len(sys.argv) > 1 else "uzun"
KLASORLER = {"esit": {"3 özellik": "sonuc_esit_3ozellik", "5 özellik": "sonuc_esit_5ozellik"},
             "uzun": {"3 özellik": "sonuc_3ozellik", "5 özellik": "sonuc_5ozellik"}}
if MOD not in KLASORLER:
    raise SystemExit("Kullanım: python plot_results.py esit   veya   python plot_results.py uzun")
DENEYLER = KLASORLER[MOD]
ONEK = "esit_" if MOD == "esit" else ""             # resim dosyalarının başına eklenir
RENKLER = {"3 özellik": "#4C78A8", "5 özellik": "#F58518"}


def oku(yol):
    with open(yol, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yukle():
    """Dönen: {etiket: (sonuc_satirlari, gecmis_satirlari)}  (dosyası olmayan deney atlanır)"""
    veri = {}
    for etiket, klasor in DENEYLER.items():
        r, h = os.path.join(klasor, "gp_results.csv"), os.path.join(klasor, "gp_history.csv")
        if os.path.exists(r) and os.path.exists(h):
            veri[etiket] = (oku(r), oku(h))
        else:
            print(f"[atlandı] '{etiket}': {klasor} içinde gp_results.csv / gp_history.csv yok")
    return veri


def seedler(rows):
    return [r for r in rows if not str(r["seed"]).startswith("baseline_")]


def baselines(rows):
    """Karşılaştırma satırları (Manhattan, Linear Conflict)."""
    return [r for r in rows if str(r["seed"]).startswith("baseline_")]


def grafik_yakinsama(veri):
    """Nesil nesil en iyi fitness (düşük = iyi). Her çizgi bir seed."""
    fig, eksenler = plt.subplots(1, len(veri), figsize=(6 * len(veri), 4), squeeze=False, sharey=True)
    for ax, (etiket, (_, hist)) in zip(eksenler[0], veri.items()):
        for seed in sorted({h["seed"] for h in hist}, key=int):
            s = [h for h in hist if h["seed"] == seed]
            ax.plot([int(h["gen"]) for h in s], [float(h["best"]) for h in s], label=f"seed {seed}")
        ax.set_title(f"{etiket}: nesil nesil en iyi fitness")
        ax.set_xlabel("nesil")
        ax.set_ylabel("fitness (düşük = iyi)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(ONEK + "gp_yakinsama.png", dpi=150)
    plt.close(fig)


def grafik_dugum(veri):
    """Her seed'in test bulmacalarında ortalama açtığı düğüm sayısı + klasik sezgisel çizgileri."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_deney = len(veri)
    genislik = 0.8 / n_deney
    for k, (etiket, (rows, _)) in enumerate(veri.items()):
        s = seedler(rows)
        x = [i + k * genislik for i in range(len(s))]
        ax.bar(x, [float(r["test_mean_expanded"]) for r in s], genislik,
               label=etiket, color=RENKLER.get(etiket))
    for b, (renk, cizgi) in zip(baselines(next(iter(veri.values()))[0]), (("red", "--"), ("green", ":"))):
        ax.axhline(float(b["test_mean_expanded"]), color=renk, linestyle=cizgi,
                   label=b["expression"].replace("_", " ").title())
    n_seed = len(seedler(next(iter(veri.values()))[0]))
    ax.set_xticks([i + 0.4 - genislik / 2 for i in range(n_seed)])
    ax.set_xticklabels([f"seed {r['seed']}" for r in seedler(next(iter(veri.values()))[0])])
    ax.set_ylabel("ortalama açılan düğüm (düşük = iyi)")
    ax.set_title("Test bulmacalarında GP formülleri vs klasik sezgiseller")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)          # legend için üstte boşluk
    ax.legend(loc="upper center", ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ONEK + "gp_dugum_karsilastirma.png", dpi=150)
    plt.close(fig)


def grafik_hiz_dogruluk(veri):
    """Her nokta bir formül. Sol-üst köşe en iyi: az düğüm + en kısa yolu bulma oranı yüksek."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for etiket, (rows, _) in veri.items():
        s = seedler(rows)
        ax.scatter([float(r["test_mean_expanded"]) for r in s],
                   [100 * float(r["test_optimal_rate"]) for r in s],
                   s=70, label=etiket, color=RENKLER.get(etiket))
    for b, renk in zip(baselines(next(iter(veri.values()))[0]), ("red", "green")):
        ax.scatter([float(b["test_mean_expanded"])], [100 * float(b["test_optimal_rate"])],
                   s=110, marker="*", color=renk, label=b["expression"].replace("_", " ").title())
    ax.set_xlabel("ortalama açılan düğüm (sola doğru = daha hızlı)")
    ax.set_ylabel("en kısa çözümü bulma oranı (%)")
    ax.set_title("Hız – doğruluk dengesi")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")                      # yıldızları kapatmasın
    fig.tight_layout()
    fig.savefig(ONEK + "gp_hiz_dogruluk.png", dpi=150)
    plt.close(fig)


def tablo(veri):
    print("\nKARŞILAŞTIRMA TABLOSU (test bulmacaları)")
    print(f"{'deney':10s} {'seed':>4s} {'ort. düğüm':>11s} {'optimal %':>10s}  formül")
    for etiket, (rows, _) in veri.items():
        for r in seedler(rows):
            print(f"{etiket:10s} {r['seed']:>4s} {float(r['test_mean_expanded']):11.1f} "
                  f"{100 * float(r['test_optimal_rate']):10.0f}  {r['expression']}")
    for b in baselines(next(iter(veri.values()))[0]):
        print(f"{'KLASİK':10s} {'-':>4s} {float(b['test_mean_expanded']):11.1f} "
              f"{100 * float(b['test_optimal_rate']):10.0f}  {b['expression']}")


if __name__ == "__main__":
    veri = yukle()
    if not veri:
        raise SystemExit("Hiç sonuç dosyası bulunamadı. Önce run_seeds.py'yi çalıştır.")
    grafik_yakinsama(veri)
    grafik_dugum(veri)
    grafik_hiz_dogruluk(veri)
    tablo(veri)
    print(f"\nKaydedildi: {ONEK}gp_yakinsama.png, {ONEK}gp_dugum_karsilastirma.png, {ONEK}gp_hiz_dogruluk.png")