import heapq
import time
from puzzle import neighbors, GOAL


def astar(start, h, node_limit):
    """Dönen sözlük: {"solved": bool, "cost": int|None, "nodes": int, "time": float}
    nodes = genişletilen düğüm sayısı. UCS için h = lambda s: 0 ver.
    h admissible/tutarlı olmayabilir: daha düşük g ile ulaşılırsa düğüm yeniden açılır."""
    t0 = time.perf_counter()
    inf = float("inf")
    g_best = {start: 0}  # Her durum için şimdiye kadar bulunan en düşük maliyet (g)
    counter = 0
    heap = [(h(start), counter, 0, start)]
    nodes = 0
    while heap:
        _, _, g, state = heapq.heappop(heap)
        if g > g_best.get(state, inf):
            continue  # eski (daha kötü) kayıt
        if state == GOAL:
            return {"solved": True, "cost": g, "nodes": nodes,
                    "time": time.perf_counter() - t0}
        if nodes >= node_limit:
            break  # Düğüm limiti: h kötüyse arama çok uzar. Limit aşılırsa çözülemedi sayılır
        nodes += 1
        for nb in neighbors(state):
            ng = g + 1
            if ng < g_best.get(nb, inf):  # Daha ucuz yol bulunduysa güncelle ve kuyruğa at. Tutarsız h'de düğümün yeniden açılmasını sağlar
                g_best[nb] = ng
                counter += 1
                heapq.heappush(heap, (ng + h(nb), counter, ng, nb))
    return {"solved": False, "cost": None, "nodes": nodes,
            "time": time.perf_counter() - t0}