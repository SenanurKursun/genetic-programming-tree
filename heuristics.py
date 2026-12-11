from features import manhattan, misplaced


def zero(state):
    return 0.0

# En uzun artan alt dizi. Çakışmayı çözmek için çıkarılması gereken taş sayısı = uzunluk - LIS
def _lis(seq):
    """En uzun artan alt dizi uzunluğu (dizi 3 elemanlı, O(n^2) yeter)."""
    best = [1] * len(seq)
    for i in range(len(seq)):
        for j in range(i):
            if seq[j] < seq[i]:
                best[i] = max(best[i], best[j] + 1)
    return max(best, default=0)

# Aynı satırda (veya sütunda) iki taş hedef satırlarında ama birbirlerinin yerini tutuyorsa biri satırdan çıkıp geri dönmek zorunda: en az 2 fazladan hamle. Manhattan bunu görmez
def linear_conflict(state):
    """Manhattan + 2 * (her satır/sütunda çakışmayı çözmek için çıkarılması gereken en az taş sayısı)."""
    extra = 0
    for r in range(3):
        cols = []
        for c in range(3):
            t = state[r * 3 + c]
            if t != 0 and (t - 1) // 3 == r:  # taşın hedef satırı bu satır
                cols.append((t - 1) % 3)
        extra += len(cols) - _lis(cols)
    for c in range(3):
        rows = []
        for r in range(3):
            t = state[r * 3 + c]
            if t != 0 and (t - 1) % 3 == c:  # taşın hedef sütunu bu sütun
                rows.append((t - 1) // 3)
        extra += len(rows) - _lis(rows)
    return manhattan(state) + 2 * extra