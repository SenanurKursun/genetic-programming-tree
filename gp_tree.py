"""
Genetik programlama algoritmasında kullanılan ağaç yapısını oluşturur.
Matematiksel işlemler, özellikler ve sabit değerler kullanılarak
8-Puzzle için farklı sezgisel fonksiyonlar üretilmesini sağlar.
"""

import math
import random
from functools import lru_cache
from features import FEATURE_NAMES, manhattan, misplaced, blank_distance
from puzzle import GOAL                # hedef durum: (1,2,3,4,5,6,7,8,0)


_GOAL_POS = {tile: i for i, tile in enumerate(GOAL)}


def conflicts(state):
    """LINEAR CONFLICT sayısı.
    İki taş aynı satırda (veya sütunda) ve ikisinin de HEDEFİ de o satırda (sütunda),
    ama birbirlerine göre sırası ters ise biri diğerinin etrafından dolaşmak zorundadır.
    Bu fazladan hamleleri Manhattan görmez; bu özellik onları sayar."""
    total = 0
    for r in range(3):                                   # satırlar
        cols = [_GOAL_POS[t] % 3 for t in state[3 * r:3 * r + 3]
                if t != 0 and _GOAL_POS[t] // 3 == r]
        total += sum(1 for i in range(len(cols)) for j in range(i + 1, len(cols)) if cols[i] > cols[j])
    for c in range(3):                                   # sütunlar
        rows = [_GOAL_POS[t] // 3 for t in state[c::3]
                if t != 0 and _GOAL_POS[t] % 3 == c]
        total += sum(1 for i in range(len(rows)) for j in range(i + 1, len(rows)) if rows[i] > rows[j])
    return total


def out_of_row_col(state):
    """Hedef satırında olmayan taş sayısı + hedef sütununda olmayan taş sayısı."""
    total = 0
    for i, t in enumerate(state):
        if t != 0:
            g = _GOAL_POS[t]
            total += (i // 3 != g // 3) + (i % 3 != g % 3)
    return total


ALL_FEATURES = {"manhattan": manhattan, "misplaced": misplaced, "blank": blank_distance,
                "conflicts": conflicts, "out_row_col": out_of_row_col}

TERMINALS = {}


@lru_cache(maxsize=200_000)
def feature_values(state):
    """Bir durumun TÜM (aktif) özelliklerini bir kez hesaplar ve hatırlar (önbellek).
    Neden? Aynı durumu A* aramasında defalarca görürüz; her seferinde yeniden
    hesaplamak eğitimi çok yavaşlatırdı. Dönen sözlüğü DEĞİŞTİRME (paylaşılıyor)."""
    return {name: float(f(state)) for name, f in TERMINALS.items()}


def use_features(names):
    """GP'nin kullanacağı özellikleri seçer. Örn: use_features(FEATURE_NAMES) -> sadece ortak 3 özellik.
    Özellik kümesi değişince önbellek temizlenir."""
    TERMINALS.clear()
    for n in names:
        TERMINALS[n] = ALL_FEATURES[n]
    feature_values.cache_clear()


use_features(tuple(FEATURE_NAMES) + ("conflicts", "out_row_col"))



def _protected_div(a, b):
    """KORUMALI BÖLME: payda sıfıra çok yakınsa 1 döndür, hata verme.
    Neden? Rastgele ağaçlarda x / 0 çıkması çok olası; program çökmesin diye."""
    return 1.0 if abs(b) < 1e-6 else a / b



FUNCS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _protected_div,
    "max": max,
    "min": min,
}
INFIX = {"+", "-", "*", "/"}  

CONST_PROB = 0.3             
CONST_RANGE = (0.0, 2.0)      


class Node:
    """Tüm düğümlerin ortak atası."""

    def evaluate(self, feats):
        raise NotImplementedError

    def __call__(self, state):
        """AĞACI FONKSİYON GİBİ ÇAĞIRMAK:  h = tree;  h(durum) -> sayı.
        A* bu sayede ağacı sıradan bir sezgisel gibi kullanır.

        Güvenlik: sonuç negatif ya da NaN/sonsuz olmasın diye düzeltilir.
        (Negatif tahmin anlamsız; NaN/sonsuz ise A*'ı bozar.)"""
        v = self.evaluate(feature_values(tuple(state)))
        if not math.isfinite(v):
            return 0.0
        return max(0.0, v)

    def depth(self):
        raise NotImplementedError

    def size(self):
        raise NotImplementedError

    def copy(self):
        raise NotImplementedError

    def subtrees(self, parent=None, index=None):
        """Ağaçtaki tüm alt ağaçları (ebeveyn, çocuk_indeksi, düğüm) olarak listeler.
        ÇAPRAZLAMA ve MUTASYON bunu kullanır: "rastgele bir alt ağaç seç" demek için."""
        raise NotImplementedError


class Terminal(Node):
    """YAPRAK: bir özellik (ör. 'manhattan'). Değeri durumdan okunur."""

    def __init__(self, name):
        assert name in TERMINALS, f"bilinmeyen özellik: {name}"
        self.name = name

    def evaluate(self, feats):
        return feats[self.name]

    def depth(self):
        return 0

    def size(self):
        return 1

    def copy(self):
        return Terminal(self.name)

    def subtrees(self, parent=None, index=None):
        return [(parent, index, self)]

    def __str__(self):
        return self.name


class Const(Node):
    """YAPRAK: sabit sayı. Formülde ağırlık/katsayı görevi görür (ör. 1.84 * manhattan)."""

    def __init__(self, value):
        self.value = float(value)

    def evaluate(self, feats):
        return self.value

    def depth(self):
        return 0

    def size(self):
        return 1

    def copy(self):
        return Const(self.value)

    def subtrees(self, parent=None, index=None):
        return [(parent, index, self)]

    def __str__(self):
        return f"{self.value:g}"


class Func(Node):
    """İÇ DÜĞÜM: bir işlem (op) ve 2 çocuk. Önce çocukları hesaplar, sonra işlemi uygular."""

    def __init__(self, op, children):
        assert op in FUNCS and len(children) == 2
        self.op = op
        self.children = list(children)

    def evaluate(self, feats):
        a = self.children[0].evaluate(feats)     # sol alt ağacın değeri
        b = self.children[1].evaluate(feats)     # sağ alt ağacın değeri
        return FUNCS[self.op](a, b)

    def depth(self):
        # Derinlik = kökten en uzak yaprağa kadar kaç düğüm geçildiği (yaprak = 0).
        return 1 + max(c.depth() for c in self.children)

    def size(self):
        # Toplam düğüm sayısı. Fitness'ta "formül uzunluğu cezası" için kullanılır.
        return 1 + sum(c.size() for c in self.children)

    def copy(self):
        # Derin kopya: evrimde ebeveyni bozmadan çocuk üretmek için şart.
        return Func(self.op, [c.copy() for c in self.children])

    def subtrees(self, parent=None, index=None):
        result = [(parent, index, self)]
        for i, c in enumerate(self.children):
            result.extend(c.subtrees(self, i))
        return result

    def __str__(self):
        a, b = self.children
        if self.op in INFIX:
            return f"({a} {self.op} {b})"
        return f"{self.op}({a}, {b})"



def random_terminal(rng):
    """Rastgele bir yaprak: %30 sabit sayı, %70 özellik."""
    if rng.random() < CONST_PROB:
        return Const(round(rng.uniform(*CONST_RANGE), 2))
    return Terminal(rng.choice(list(TERMINALS)))


def random_tree(rng, max_depth, method="grow"):
    """Rastgele ağaç üretir.
    method='full' : tüm dallar tam max_depth'e kadar iner (dolu, dengeli ağaç).
    method='grow' : dallar daha erken yaprakla bitebilir (farklı boyutlarda ağaçlar).
    İkisini karıştırmak (aşağıdaki ramped half-and-half) başlangıçta çeşitlilik sağlar."""
    if max_depth == 0 or (method == "grow" and rng.random() < 0.3):
        return random_terminal(rng)
    op = rng.choice(list(FUNCS))
    return Func(op, [random_tree(rng, max_depth - 1, method) for _ in range(2)])


def ramped_half_and_half(rng, n, min_depth=2, max_depth=5):
    """Başlangıç popülasyonu: derinlikler min..max arasında dönüşümlü,
    yarısı 'full' yarısı 'grow'. Amaç: ilk nesilde olabildiğince çeşitli formüller."""
    population = []
    for i in range(n):
        depth = min_depth + i % (max_depth - min_depth + 1)
        method = "full" if i % 2 == 0 else "grow"
        population.append(random_tree(rng, depth, method))
    return population



if __name__ == "__main__":
    state = (2, 8, 3, 1, 6, 4, 7, 0, 5)  
    print("özellikler:", feature_values(state))

    # Elle kurulmuş ağaç:  manhattan + 0.5 * misplaced
    t = Func("+", [Terminal("manhattan"), Func("*", [Const(0.5), Terminal("misplaced")])])
    print("elle ağaç :", t, "->", t(state), "| derinlik", t.depth(), "| boyut", t.size())
    manual = feature_values(state)["manhattan"] + 0.5 * feature_values(state)["misplaced"]
    assert abs(t(state) - manual) < 1e-9

    # Korumalı bölme ve negatif değer kırpma
    assert Func("/", [Const(5), Const(0)])(state) == 1.0
    assert Func("-", [Const(1), Const(9)])(state) == 0.0

    # Rastgele popülasyon
    rng = random.Random(42)
    pop = ramped_half_and_half(rng, 10, 2, 5)
    for tree in pop:
        assert tree.depth() <= 5
        assert tree(state) >= 0.0
        assert tree.copy().__str__() == str(tree)
    print("rastgele örnekler:")
    for tree in pop[:4]:
        print("  ", tree, "->", round(tree(state), 3))
    print("tamam, tüm testler geçti")