def evaluate(h, instances, node_limit=5000):
    """Gerçek evaluate ile AYNI imza ve AYNI çıktı anahtarları. Sahte sonuç döner:
    h değeri optimal maliyete ne kadar yakınsa o kadar az düğüm, h fazla büyükse suboptimal maliyet."""
    results = []
    for inst in instances:
        state, opt = inst["state"], inst["optimal"]
        hv = h(state)
        nodes = int(100 + 60 * abs(hv - opt))  # SAHTE model: h değeri optimale ne kadar yakınsa o kadar az düğüm. Gerçek arama yok; yalnızca GA/GP kodunu test etmek için
        solved = nodes <= node_limit
        cost = opt + 2 * int(max(0.0, hv - opt) // 4) if solved else None  # h optimali aşarsa (admissible değilse) suboptimal maliyet döner, gerçek davranışı taklit eder
        results.append({
            "state": state,
            "solved": solved,
            "cost": cost,
            "nodes": min(nodes, node_limit),
            "time": nodes * 1e-5,
            "optimal": bool(solved and cost == opt),
        })
    return results