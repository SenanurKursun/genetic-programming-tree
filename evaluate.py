from search import astar


def evaluate(h, instances, node_limit=5000):
    """instances: [{"state": tuple, "optimal": int}, ...]
    Dönen: tahta başına sözlük listesi. Anahtarlar:
    state, solved, cost, nodes, time, optimal"""
    results = []
    for inst in instances:
        r = astar(inst["state"], h, node_limit)  	# Her tahta için ayrı arama. Sonuç tahta başına sözlük, ortalama alma işi çağıran tarafta (fitness / deney kodu)
        results.append({
            "state": inst["state"],
            "solved": r["solved"],
            "cost": r["cost"],
            "nodes": r["nodes"],
            "time": r["time"],
            "optimal": bool(r["solved"] and r["cost"] == inst["optimal"]),
        })
    return results