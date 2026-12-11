import random
from puzzle import GOAL, random_state
from search import astar
from heuristics import zero, manhattan, linear_conflict
from make_data import bfs_all_distances

DIST = bfs_all_distances()


def test_goal_cost_zero():
    r = astar(GOAL, manhattan, 100)
    assert r["solved"] and r["cost"] == 0


def test_astar_optimal():
    rng = random.Random(0)
    for _ in range(5):
        s = random_state(rng)
        assert astar(s, manhattan, 100000)["cost"] == DIST[s]


def test_ucs_optimal_on_easy_boards():
    # UCS derin tahtalarda tüm durum uzayını gezer, bu yüzden sığ tahtalarla test ediyoruz
    easy = [s for s, d in DIST.items() if 8 <= d <= 12][:5]
    for s in easy:
        assert astar(s, zero, 200000)["cost"] == DIST[s]


def test_node_limit():
    far = max(DIST, key=DIST.get)
    r = astar(far, zero, 1)
    assert not r["solved"] and r["cost"] is None


def test_linear_conflict_admissible():
    rng = random.Random(1)
    for _ in range(200):
        s = random_state(rng)
        assert manhattan(s) <= linear_conflict(s) <= DIST[s]