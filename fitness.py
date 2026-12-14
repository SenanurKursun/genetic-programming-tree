"""Fitness (DÜŞÜK = İYİ). Kişi 1'in evaluate'ini ve features.py'sini kullanır.
h(state) = sum( w_i * özellik_i(state) ).  Hangi özellikler kullanılacağı `idx` ile seçilir
(varsayılan: hepsi; ablation'da bir özellik çıkarmak için kullanılır)."""
from evaluate import evaluate
from features import features, FEATURE_NAMES

NODE_LIMIT = 5000        # README'deki öneri; takımın kararına göre değişir
SUBOPT_PENALTY = 200     # optimalden her 1 adım fazla için eklenen ceza (düğüm cinsinden)
FAIL_PENALTY = 5000      # düğüm limitinde çözemezse eklenen ceza


def make_h(w, idx=None):
    """Ağırlık vektöründen h(state)->float. idx: kullanılan özelliklerin sırası (0=manhattan, 1=misplaced, 2=blank)."""
    idx = tuple(range(len(w))) if idx is None else tuple(idx)
    assert len(idx) == len(w)

    def h(state):
        f = features(state)
        return float(sum(wi * f[i] for wi, i in zip(w, idx)))
    return h


def fitness(w, instances, idx=None, node_limit=None):
    """Tahta başına: düğüm sayısı + optimalden sapma cezası (+ çözemezse FAIL_PENALTY). Ortalaması alınır."""
    results = evaluate(make_h(w, idx), instances, node_limit or NODE_LIMIT)
    total = 0.0
    for r, inst in zip(results, instances):
        total += r["nodes"]
        if not r["solved"]:
            total += FAIL_PENALTY
        else:
            total += SUBOPT_PENALTY * (r["cost"] - inst["optimal"])
    return total / len(results)


def summarize(w, instances, idx=None, node_limit=None):
    """Raporlama özeti."""
    rs = evaluate(make_h(w, idx), instances, node_limit or NODE_LIMIT)
    n = len(rs)
    return {"mean_nodes": sum(r["nodes"] for r in rs) / n,
            "solved_ratio": sum(r["solved"] for r in rs) / n,
            "optimal_ratio": sum(r["optimal"] for r in rs) / n,
            "mean_time": sum(r["time"] for r in rs) / n}


def is_admissible(w, instances, idx=None):
    """Verilen tahtalarda h(s) <= gerçek optimal maliyet mi? (Hepsi için doğruysa True.)"""
    h = make_h(w, idx)
    return all(h(inst["state"]) <= inst["optimal"] + 1e-9 for inst in instances)
