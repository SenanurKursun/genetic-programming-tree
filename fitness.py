"""Fitness ve değerlendirme yardımcıları (DÜŞÜK FITNESS = DAHA İYİ).

Ağırlık vektörü `w` ile tanımlanan sezgisel:
    h(state) = sum(w_i * ozellik_i(state))
Burada `idx`, `features.py`'deki 3 özellikten hangilerinin kullanılacağını seçer:
    0 = manhattan, 1 = misplaced, 2 = blank_distance
"""
from evaluate import evaluate
from features import features, FEATURE_NAMES

# Ortak deney ayarları ve fitness ceza katsayıları:
NODE_LIMIT = 5000        # Bir tahta için A* düğüm açma üst sınırı
SUBOPT_PENALTY = 200     # Optimal maliyetten fazla her 1 hamle için eklenen ceza (düğüm eşdeğeri)
FAIL_PENALTY = 5000      # Düğüm limitinde çözülemeyen tahta için eklenen ceza


def make_h(weights, idx=None):
    """Verilen ağırlık vektöründen A* tarafından çağrılabilecek `h(state) -> float` fonksiyonu üretir.

    `idx=None` iken tüm ağırlıklar sırayla 0, 1, 2 özellikleriyle eşleşir.
    Ablation deneylerinde bir özellik çıkarıldığında örn. `idx=(0, 2)` verilir.
    """
    feature_indices = tuple(range(len(weights))) if idx is None else tuple(idx)
    assert len(feature_indices) == len(weights), "Ağırlık sayısı ile seçilen özellik sayısı eşit olmalı"

    def h(state):
        state_features = features(state)
        return float(sum(weight * state_features[i] for weight, i in zip(weights, feature_indices)))

    return h


def fitness(weights, instances, idx=None, node_limit=None):
    """Eğitim kümesindeki tüm tahtalar üzerinde ortalama fitness maliyetini hesaplar.

    Her tahta için:
      - Açılan düğüm sayısı doğrudan maliyete eklenir (az düğüm = iyi).
      - Tahta çözülemediyse `FAIL_PENALTY` (5000) ceza eklenir.
      - Tahta çözüldü ama optimalden uzunsa `SUBOPT_PENALTY * (cost - optimal)` cezası eklenir.
    """
    limit = node_limit or NODE_LIMIT
    results = evaluate(make_h(weights, idx), instances, limit)

    total_cost = 0.0
    for result, instance in zip(results, instances):
        total_cost += result["nodes"]
        if not result["solved"]:
            total_cost += FAIL_PENALTY
        else:
            total_cost += SUBOPT_PENALTY * (result["cost"] - instance["optimal"])

    return total_cost / len(results)


def summarize(weights, instances, idx=None, node_limit=None):
    """Doğrulama veya test kümesi üzerinde özet metrikleri hesaplar.

    Not: Buradaki `optimal_ratio`, tüm tahtalar (n) içindeki `cost == optimal` oranıdır.
    Raporlamada "çözülenler içinde optimal oranı" istenirse `optimal_ratio / solved_ratio` kullanılır.
    """
    limit = node_limit or NODE_LIMIT
    results = evaluate(make_h(weights, idx), instances, limit)
    total_boards = len(results)

    return {
        "mean_nodes": sum(r["nodes"] for r in results) / total_boards,
        "solved_ratio": sum(r["solved"] for r in results) / total_boards,
        "optimal_ratio": sum(r["optimal"] for r in results) / total_boards,
        "mean_time": sum(r["time"] for r in results) / total_boards,
    }


def is_admissible(weights, instances, idx=None):
    """Verilen tahta örnekleminde h(s) <= gerçek optimal maliyet koşulunu kontrol eder.

    1e-9 toleransı kayan nokta (float) yuvarlama hatalarından kaynaklı yanlış uyarıları önlemek içindir.
    Not: Bu fonksiyon örneklem kontrolüdür; gerçek admissibility garantisini matematiksel kanıt verir.
    """
    h = make_h(weights, idx)
    return all(h(instance["state"]) <= instance["optimal"] + 1e-9 for instance in instances)
