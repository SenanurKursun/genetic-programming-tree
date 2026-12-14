# Baseline yöntemlerini test.json (200 tahta) üzerinde çalıştırıp özet tablo basar.
# Baseline'lar deterministik olduğu için seed gerekmez.
import time

from make_data import load_instances
from evaluate import evaluate
from heuristics import zero, manhattan, linear_conflict

BASELINES = [
    ("UCS", zero, 200000),   # UCS (h=0) 5000 limitte neredeyse hiçbir tahtayı çözemediği için 200.000 limit kullanır
    ("A*+Manhattan", manhattan, 5000),
    ("A*+linear_conflict", linear_conflict, 5000),
]


def summarize(res):
    n = len(res)
    solved = [r for r in res if r["solved"]]
    avg_nodes = sum(r["nodes"] for r in res) / n
    solved_rate = len(solved) / n
    optimal_rate = (
        sum(r["optimal"] for r in solved) / len(solved) if solved else 0.0
    )
    return avg_nodes, solved_rate, optimal_rate


if __name__ == "__main__":
    test = load_instances("data/test.json")
    print(f"{'yöntem':20s} {'ort. düğüm':>11s} {'çözülen':>8s} {'optimal':>8s} {'süre':>8s}")
    for name, h, limit in BASELINES:
        t0 = time.perf_counter()
        res = evaluate(h, test, node_limit=limit)
        dt = time.perf_counter() - t0
        nodes, sr, orr = summarize(res)
        print(f"{name:20s} {nodes:11.1f} {sr:8.3f} {orr:8.3f} {dt:7.1f}s")