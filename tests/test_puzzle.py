import random
from puzzle import GOAL, neighbors, is_solvable, random_state
from features import manhattan, misplaced, blank_distance, features


def test_neighbors_counts():
    assert len(neighbors(GOAL)) == 2                      # boşluk köşede
    assert len(neighbors((1, 2, 3, 4, 0, 5, 6, 7, 8))) == 4  # boşluk ortada


def test_solvable():
    assert is_solvable(GOAL)
    assert not is_solvable((2, 1, 3, 4, 5, 6, 7, 8, 0))


def test_random_state_seeded():
    a = random_state(random.Random(1))
    b = random_state(random.Random(1))
    assert a == b and is_solvable(a)


def test_features():
    assert features(GOAL) == (0, 0, 0)
    s = (1, 2, 3, 4, 5, 6, 7, 0, 8)
    assert manhattan(s) == 1
    assert misplaced(s) == 1
    assert blank_distance(s) == 1