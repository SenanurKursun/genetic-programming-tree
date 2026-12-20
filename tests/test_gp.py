"""GP kodunun testleri (Kişi 3).  Çalıştır:  python -m pytest tests"""
import random

from features import FEATURE_NAMES, manhattan, misplaced
from gp import MAX_DEPTH, crossover, mutate, save_tree, load_tree
from gp_tree import (Const, Func, Terminal, TERMINALS, ramped_half_and_half,
                     random_tree, use_features)
from puzzle import random_state

TUM_OZELLIKLER = tuple(FEATURE_NAMES) + ("conflicts", "out_row_col")


def test_tree_value_matches_formula():
    # manhattan + 0.5 * misplaced
    state = (2, 8, 3, 1, 6, 4, 7, 0, 5)
    t = Func("+", [Terminal("manhattan"), Func("*", [Const(0.5), Terminal("misplaced")])])
    assert t(state) == manhattan(state) + 0.5 * misplaced(state)


def test_protected_division_and_clipping():
    state = (2, 8, 3, 1, 6, 4, 7, 0, 5)
    assert Func("/", [Const(5), Const(0)])(state) == 1.0   # sıfıra bölme -> 1
    assert Func("-", [Const(1), Const(9)])(state) == 0.0   # negatif tahmin -> 0


def test_any_tree_is_valid_heuristic():
    rng = random.Random(0)
    for t in ramped_half_and_half(rng, 30, 2, 5):
        for _ in range(5):
            v = t(random_state(rng))
            assert isinstance(v, float) and v >= 0.0


def test_operators_respect_max_depth():
    rng = random.Random(1)
    pop = ramped_half_and_half(rng, 20, 2, 5)
    for _ in range(300):
        a, b = rng.choice(pop), rng.choice(pop)
        assert crossover(rng, a, b).depth() <= MAX_DEPTH
        assert mutate(rng, a).depth() <= MAX_DEPTH


def test_operators_do_not_modify_parents():
    rng = random.Random(2)
    a, b = random_tree(rng, 4, "full"), random_tree(rng, 4, "full")
    sa, sb = str(a), str(b)
    for _ in range(50):
        crossover(rng, a, b)
        mutate(rng, a)
    assert str(a) == sa and str(b) == sb


def test_json_roundtrip(tmp_path):
    rng = random.Random(3)
    t = random_tree(rng, 4, "full")
    path = str(tmp_path / "tree.json")
    save_tree(path, t, 1.23, 3)
    assert str(load_tree(path)) == str(t)


def test_use_features_limits_terminals():
    try:
        use_features(FEATURE_NAMES)                        # sadece ortak 3 özellik
        assert tuple(TERMINALS) == tuple(FEATURE_NAMES)
        rng = random.Random(4)
        for _ in range(50):
            assert "conflicts" not in str(random_tree(rng, 4, "full"))
    finally:
        use_features(TUM_OZELLIKLER)                       # varsayılana dön


def test_budget_accounting():
    # 24 değerlendirme, popülasyon 8 -> 3 tur (ilk popülasyon dahil). Takımın "16 x 9 = 144" kuralıyla aynı mantık.
    from gp import get_data, run_gp
    train, _ = get_data()
    best, fit, hist = run_gp(0, 24, train[:3], verbose=False, pop_size=8)
    assert len(hist) == 3
    assert best.depth() <= MAX_DEPTH