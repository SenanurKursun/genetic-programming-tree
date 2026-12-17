"""Kısıtlı Genetik Algoritma (Admissible GA).

Teorik garanti:
  Üç özelliğin (manhattan, misplaced, blank) her biri tek başına admissible'dır;
  yani hiçbir durumda gerçek optimal maliyeti h*(s) aşmaz.
  Eğer ağırlıklar negatif değilse (w_i >= 0) ve toplamları <= 1 ise:
      h(s) = sum(w_i * f_i(s)) <= sum(w_i * h*(s)) = (sum(w_i)) * h*(s) <= h*(s)
  olur. Yani ağırlıklı toplam da mutlaka admissible kalır ve A* optimal çözüm verir.
"""
from ga import run_ga


def repair_simplex(weights):
    """Ağırlık vektörünü w_i >= 0 ve sum(w) <= 1 koşulunu sağlayan alana onarır.

    1) Negatif ağırlıklar 0'a çekilir (aksi halde h değeri tutarsız veya negatif olabilir).
    2) Toplam 1'den büyükse tüm ağırlıklar toplama bölünerek toplam tam 1'e indirilir.
    """
    non_negative = [max(0.0, weight) for weight in weights]
    total_weight = sum(non_negative)
    if total_weight > 1.0:
        return [weight / total_weight for weight in non_negative]
    return non_negative


def init_simplex(n_genes):
    """Kısıtlı alan (simpleks) içinden rastgele başlangıç ağırlık vektörü üretir.

    Önce rastgele pozitif sayılar üretilip toplam 1'e normalize edilir,
    ardından k in [0.5, 1.0] ile ölçeklenerek toplamın 0.5–1.0 arasında
    çeşitli değerler alması sağlanır (çok küçük ağırlıklar A*'ı UCS'ye yaklaştırıp yavaşlatmasın diye >= 0.5).
    """
    def initializer(rng):
        raw_weights = [rng.random() for _ in range(n_genes)]
        total = sum(raw_weights)
        scale = rng.uniform(0.5, 1.0)
        return [weight / total * scale for weight in raw_weights]
    return initializer


def run_constrained_ga(fitness_fn, n_genes, **kwargs):
    """Kısıtlı GA çalıştırıcısı: `ga.py`'deki aynı GA döngüsünü [0, 1] sınırı ve `repair_simplex` ile çağırır."""
    return run_ga(
        fitness_fn,
        init_simplex(n_genes),
        n_genes,
        lo=0.0,
        hi=1.0,
        repair=repair_simplex,
        **kwargs,
    )
