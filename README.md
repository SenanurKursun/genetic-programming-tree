# Evolutionary A* Heuristics (8-puzzle)

8-puzzle için A* sezgiseli (h) GA ve GP ile evriltiliyor. UCS, A*+Manhattan ve rastgele arama baseline olarak kullanılıyor. Bu dosya ekibin ortak kararlarını içerir. Bir karar değişirse önce burası güncellenir.

## 1. Durum temsili

- Durum: 9 elemanlı tuple, satır sırasıyla. `0` boşluktur.
- Hedef: `(1, 2, 3, 4, 5, 6, 7, 8, 0)`
- Her hamlenin maliyeti 1.
- Çözülebilirlik: boşluk hariç inversiyon sayısı çift ise çözülebilir.

## 2. Sezgisel arayüzü

```python
h(state) -> float
```

GA ve GP'nin ürettiği her sezgisel bu imzayla çağrılabilir olmalı.
Admissible: h(state) hiçbir zaman gerçek optimal maliyetten büyük değildir.

## 3. Özellikler (`features.py`)

Sıra sabittir, GA ağırlık vektörü bu sıraya bağlıdır:

| # | Ad | Tanım |
|---|---|---|
| 0 | `manhattan` | Boşluk hariç taşların hedefe Manhattan uzaklıkları toplamı |
| 1 | `misplaced` | Hedefte olmayan taş sayısı (boşluk hariç) |
| 2 | `blank` | Boşluğun hedef konumuna (sağ alt köşe) Manhattan uzaklığı |

`features(state)` bu sırayla bir tuple döner. GA ve GP özellikleri yalnızca buradan alır.

## 4. Arama (`search.py`)

- `astar(start, h, node_limit)`: UCS için `h = lambda s: 0` verilir.
- **Düğüm:** kuyruktan çıkarılıp genişletilen düğüm sayısı.
- Daha düşük g ile ulaşılan durum yeniden açılır. Admissible veya tutarlı olmayan evrimsel sezgiseller için gereklidir.
- Admissible olmayan h ile bulunan çözüm optimal olmayabilir.
- Düğüm limiti aşılırsa `solved=False`, `cost=None`.

## 5. `evaluate` formatı

```python
from evaluate import evaluate          # gerçek
# from mock_evaluate import evaluate   # sahte, aynı imza
evaluate(h, instances, node_limit=5000) -> list[dict]
```

`instances`: `[{"state": (...), "optimal": 14}, ...]`. Buradaki `optimal` gerçek optimal maliyettir (int).

Her tahta için bir sözlük döner:

| Anahtar | Tip | Anlamı |
|---|---|---|
| `state` | tuple | Tahta |
| `solved` | bool | Düğüm limiti içinde çözüldü mü |
| `cost` | int veya None | Bulunan çözümün maliyeti, çözülemediyse None |
| `nodes` | int | Genişletilen düğüm sayısı |
| `time` | float | Saniye |
| `optimal` | bool | `cost == optimal`. Dikkat: sonuçtaki `optimal` bool, girdideki `optimal` int |

Ceza ve fitness hesabı GA/GP sahiplerinin sorumluluğundadır.

## 6. Veri

- `python make_data.py` ile üretilir, seed 42. Çıktılar `data/` altındadır.
- `train.json` (100 tahta), `val.json` (100), `test.json` (200). Kümeler birbirini kesmez.
- `optimal_costs.json`: tüm 181.440 çözülebilir durumun optimal maliyeti (hedeften BFS). En derin durum 31 hamle.
- Okumak için:

```python
from make_data import load_instances
train = load_instances("data/train.json")
```

## 7. Baseline notu

UCS (h=0) derin tahtalarda neredeyse tüm durum uzayını gezer. 5000 düğüm limitinde train kümesindeki 100 tahtadan yalnızca 1'ini çözdü (A*+Manhattan 90/100, A*+misplaced 25/100). Bu yüzden UCS için düğüm limiti 200.000 olarak kullanılır, tek koşu yapılır (deterministik, seed gerekmez). 
UCS test.json'un tamamında (200 tahta) çalıştırıldı, 200/200 çözdü (190 sn).

## 8. Eşit fitness bütçesi (karar)

Tüm evrimsel yöntemler (GA, kısıtlı GA, GP, rastgele arama) aynı bütçeyi kullanır: 144 çağrı (16 birey x (ilk popülasyon + 8 nesil)).

**1 çağrı = bir adayın (bir h'nin) train.json'un tamamında (100 tahta) bir kez değerlendirilmesi.**

Her yöntem 5 seed ile çalıştırılır: 0, 1, 2, 3, 4. Eğitim ve test düğüm limiti aynıdır: 5000. Baseline'lar (UCS, A*+Manhattan, A*+linear conflict) deterministiktir, seed gerekmez.

Fitness formülü ve ceza değerleri her yöntemin kendi sorumluluğundadır ve raporda belirtilir:

- GA: SUBOPT_PENALTY=200 (optimalden her fazla adım için), FAIL_PENALTY=5000 (çözülemezse)
- GP: log10(düğüm) + göreli sapma cezası

Yöntemler fitness değerine göre karşılaştırılmaz. Son karşılaştırma test.json (200 tahta, limit 5000) üzerinde şu ölçütlerle yapılır:

- Ortalama düğüm sayısı
- Çözülen oranı = çözülen tahta sayısı / 200
- Optimal oranı = çözülenler içinde `cost == optimal` olanların oranı

Ana karşılaştırmada GA ve GP yalnızca Bölüm 3'teki 3 özelliği kullanır. Özellik çıkarma (ablation) ve GP'nin 5 özellikli deneyi ek analizdir.

Ölçüm (train, 100 tahta, limit 5000): Manhattan 6,7 sn (90/100 çözüldü), misplaced 11,1 sn (25/100), h=0 7,8 sn (1/100). Tahta başına yaklaşık 0,07-0,11 sn. Bütçe tahmini: bir çağrı yaklaşık 7-11 sn, bir koşu (144 çağrı) yaklaşık 15-25 dk, yöntem başına 5 seed yaklaşık 1,5-2 saat.
Ortalama düğüm sayısı, çözülemeyenler dahil tüm tahtalar üzerinden hesaplanır (limite dayanan tahta için düğüm sayısı limit kadardır).

Baseline sonuçları (test.json, 200 tahta):
| Yöntem | Limit | Ort. düğüm | Çözülen | Optimal |
|---|---|---|---|---|
| UCS | 200.000 | 94.601,5 | 1,000 | 1,000 |
| A*+Manhattan | 5000 | 1.529,9 | 0,915 | 1,000 |
| A*+linear_conflict | 5000 | 957,1 | 0,975 | 1,000 |

## 9. Dosyalar ve sorumlular

| Dosya | Sorumlu |
|---|---|
| `puzzle.py`, `features.py`, `heuristics.py`, `search.py`, `evaluate.py`, `mock_evaluate.py`, `make_data.py`, `plots.py` | Zeynep Ekinci |
| `ga.py`, `fitness.py`, `ga_constrained.py`, `random_search.py` | Şevval Arslan |
| `gp_tree.py`, `gp.py`, `gp_fitness.py` | Senanur Kurşun |
| `run_experiments.py`, `stats.py` | Senanur Turunç |

Veri: `data/`, grafikler: `figures/`, testler: `tests/`.

GP sonuçları `best_gp_seed{N}.json` olarak kaydedilir. `from gp import load_tree` ile yüklenen ağaç doğrudan `h(state)` gibi çağrılabilir ve `evaluate`'e verilebilir.

## 10. Çalıştırma

Ortam kurulumu ve testler:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pytest numpy pandas scipy matplotlib

python make_data.py
python -m pytest tests
```

### Hızlı demo (mevcut sonuç dosyalarını ezmeden)

```bash
# GA, kısıtlı GA ve rastgele arama hızlı eğitim demosu
python run_k2.py --pop 6 --gens 2 --train-n 20 --seeds 0 --out /tmp/demo_k2.csv --hist /tmp/demo_hist.csv

# Tüm yöntemlerin 200 test tahtasında değerlendirilmesi (UCS hariç, ~15-20 sn)
python run_experiments.py --skip-ucs --out /tmp/demo_results.csv

# Özet tablo ve karşılaştırma grafiği
python stats.py report /tmp/demo_results.csv
python stats.py plot /tmp/demo_results.csv
```

### Tam deneyler

```bash
# GA, kısıtlı GA ve rastgele arama (5 seed)
python run_k2.py --pop 16 --gens 8 --seeds 0 1 2 3 4 --test --out results_main.csv --hist history_main.csv

# GP (5 seed)
python run_seeds.py

# UCS dahil tüm yöntemlerin test.json değerlendirmesi ve sonuç dosyaları
python run_experiments.py
python stats.py report results.csv
python stats.py plot results.csv
```

## 11. Çalışma kuralları

- Ortak dosyalarda (`puzzle.py`, `features.py`, `evaluate.py`) imza değişikliği önce ekibe bildirilir.
- Rastgelelik her zaman `random.Random(seed)` ile alınır, global `random` kullanılmaz.