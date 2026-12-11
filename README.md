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

UCS (h=0) derin tahtalarda neredeyse tüm durum uzayını gezer. 5000 düğüm limitiyle çoğu tahtayı çözemez. UCS için ayrı bir yüksek limit (öneri: 200.000) veya "çözülen tahta oranı" raporlanır. Toplantıda karara bağlanacak.

## 8. Eşit fitness bütçesi (öneri, toplantıda onaylanacak)

Tüm evrimsel yöntemler (GA, kısıtlı GA, GP, rastgele arama) aynı sayıda `evaluate` çağrısı kullanır: [ ] çağrı. Her yöntem [ ] farklı seed ile çalıştırılır. Eğitim ve test düğüm limiti aynıdır: 5000 (öneri).

## 9. Dosyalar ve sorumlular

| Dosya | Sorumlu |
|---|---|
| `puzzle.py`, `features.py`, `heuristics.py`, `search.py`, `evaluate.py`, `mock_evaluate.py`, `make_data.py`, `plots.py` | Kişi 1 |
| `ga.py`, `fitness.py`, `ga_constrained.py`, `random_search.py` | Kişi 2 |
| `gp_tree.py`, `gp.py`, `gp_fitness.py` | Kişi 3 |
| `run_experiments.py`, `stats.py` | Kişi 4 |

Veri: `data/`, grafikler: `figures/`, testler: `tests/`.

## 10. Çalıştırma

```
python make_data.py
python -m pytest tests
```

## 11. Çalışma kuralları

- Ortak dosyalarda (`puzzle.py`, `features.py`, `evaluate.py`) imza değişikliği önce ekibe bildirilir.
- Rastgelelik her zaman `random.Random(seed)` ile alınır, global `random` kullanılmaz.
- Commit'ler küçük ve açıklayıcı olur.