FEATURE_NAMES = ("manhattan", "misplaced", "blank")


def manhattan(state):
    """Boşluk hariç taşların hedefe Manhattan uzaklıkları toplamı."""
    total = 0
    for i, t in enumerate(state):
        if t == 0:  # Boşluk sayılmaz; sayılırsa h gerçek maliyeti aşabilir ve admissible olmaz
            continue
        r, c = divmod(i, 3)
        gr, gc = divmod(t - 1, 3)  # t taşının hedef indeksi t-1
        total += abs(r - gr) + abs(c - gc)
    return total

# Yanlış yerdeki her taş en az 1 hamle ister, bu yüzden admissible. Her zaman manhattan'dan küçük veya eşittir, yani daha az bilgilidir
def misplaced(state):
    """Hedefte olmayan taş sayısı (boşluk hariç)."""
    return sum(1 for i, t in enumerate(state) if t != 0 and t != i + 1)

# Boşluğun sağ alt köşeye uzaklığı. Tek başına admissible, ama manhattan ile toplanırsa aynı hamleleri iki kez sayabilir. GA/GP için ek özellik
def blank_distance(state):
    """Boşluğun hedef konumuna (sağ alt köşe, 2,2) Manhattan uzaklığı."""
    r, c = divmod(state.index(0), 3)
    return abs(r - 2) + abs(c - 2)

# Sıra FEATURE_NAMES ile aynı olmalı; GA ağırlık vektörü bu sıraya bağlı
def features(state):
    """FEATURE_NAMES sırasıyla özellik tuple'ı döner."""
    return (manhattan(state), misplaced(state), blank_distance(state))