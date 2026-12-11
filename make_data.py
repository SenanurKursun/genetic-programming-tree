import json
import os
import random
from collections import deque
from puzzle import GOAL, neighbors

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def bfs_all_distances():
    """Hedeften BFS. {state: optimal_mesafe} sözlüğü döner."""
    dist = {GOAL: 0}
    q = deque([GOAL])
    while q:
        s = q.popleft()
        for nb in neighbors(s):
            if nb not in dist:
                dist[nb] = dist[s] + 1
                q.append(nb)
    return dist


def sample_split(dist, seed, n_train, n_val, n_test):
    """Birbirini kesmeyen üç küme döner (her biri {"state", "optimal"} listesi)."""
    rng = random.Random(seed)
    states = sorted(dist)  # deterministik sıra
    rng.shuffle(states)
    picked = states[:n_train + n_val + n_test]

    def pack(chunk):
        return [{"state": list(s), "optimal": dist[s]} for s in chunk]

    return (pack(picked[:n_train]),
            pack(picked[n_train:n_train + n_val]),
            pack(picked[n_train + n_val:]))


def load_instances(path):
    """JSON'dan instances okur, state'leri tuple'a çevirir."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [{"state": tuple(d["state"]), "optimal": d["optimal"]} for d in data]


if __name__ == "__main__":
    dist = bfs_all_distances()
    print("durum sayısı:", len(dist), "| maks. derinlik:", max(dist.values()))
    train, val, test = sample_split(dist, seed=42, n_train=100, n_val=100, n_test=200)
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, data in (("train", train), ("val", val), ("test", test)):
        with open(os.path.join(DATA_DIR, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f)
    with open(os.path.join(DATA_DIR, "optimal_costs.json"), "w", encoding="utf-8") as f:
        json.dump({",".join(map(str, s)): d for s, d in dist.items()}, f)
    print("data/ yazıldı")