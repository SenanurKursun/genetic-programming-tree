"""8-puzzle ortamı. Durum: 9'luk tuple, 0 = boşluk."""
import random

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def neighbors(state):
    """state'ten tek hamlede ulaşılan durumların listesi."""
    i = state.index(0)  # Boşluğun (0) indeksi. Tahta 3x3 ama tuple tek boyutlu; satır/sütunu divmod ile buluyoruz
    r, c = divmod(i, 3)
    result = []
    # Dört yön: yukarı, aşağı, sol, sağ. Tahta dışına çıkan hamleler aşağıdaki if ile elenir
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            j = nr * 3 + nc
            s = list(state)
            s[i], s[j] = s[j], s[i]   # Boşlukla komşu taşın yerini değiştirmek = bir hamle. Tuple değişmez olduğu için önce listeye çevirdik
            result.append(tuple(s))
    return result


def is_solvable(state):
    """Boşluk hariç inversiyon sayısı çiftse çözülebilir."""
    tiles = [t for t in state if t != 0]
    # Çözülebilirlik kuralı (3x3): boşluk hariç inversiyon sayısı çiftse çözülebilir. Hedefin inversiyonu 0'dır ve hiçbir hamle bu paritesi değiştirmez
    inv = sum(1 for a in range(8) for b in range(a + 1, 8) if tiles[a] > tiles[b])
    return inv % 2 == 0


def random_state(rng):
    """rng: random.Random(seed). Çözülebilir rastgele durum döner."""
    # Permütasyonların yarısı çözülebilir; çözülemeyeni atıp tekrar deniyoruz. rng dışarıdan seed'li geldiği için sonuç tekrar üretilebilir
    while True:
        s = list(GOAL)
        rng.shuffle(s)
        s = tuple(s)
        if is_solvable(s):
            return s