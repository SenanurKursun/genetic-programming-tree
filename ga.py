"""Genetik Algoritma (GA) çekirdeği.

Bu dosyada her birey, 8-puzzle sezgiseli h(s) için 3 gerçek sayıdan oluşan
bir ağırlık vektörüdür: [w_manhattan, w_misplaced, w_blank].
Temel akış:
  1. Başlangıç popülasyonunu oluştur (gerekirse repair ile kısıtlı alana çek).
  2. Her nesilde tüm bireylerin fitness (maliyet) değerini hesapla (DÜŞÜK = İYİ).
  3. Elitizm ile en iyi `elite` bireyi doğrudan sonraki nesle aktar.
  4. Kalan yerleri turnuva seçimi + aritmetik çaprazlama + Gauss mutasyonu ile doldur.
"""
import random


def tournament(pop, fits, k, rng):
    """Turnuva seçimi: popülasyondan rastgele `k` aday seçer, en düşük fitness'lıyı döndürür.

    `k` büyürse seçilim baskısı (selection pressure) artar ve algoritma daha hızlı
    yakınsar, ancak çeşitlilik azalıp erken yerel optimuma takılma riski yükselir.
    """
    candidate_indices = rng.sample(range(len(pop)), k)
    winner_index = min(candidate_indices, key=lambda idx: fits[idx])  # düşük fitness = daha iyi birey
    return pop[winner_index]


def arithmetic_crossover(parent_a, parent_b, rng):
    """Aritmetik çaprazlama: iki ebeveynin ağırlıklı ortalamasından iki çocuk üretir.

    alpha in [0, 1] rastgele seçilir:
      cocuk_1 = alpha * a + (1 - alpha) * b
      cocuk_2 = (1 - alpha) * a + alpha * b
    Gerçek sayı vektörlerinde çocukların ebeveynler arasındaki aralıkta kalmasını sağlar.
    """
    alpha = rng.random()
    child_1 = [alpha * gene_a + (1.0 - alpha) * gene_b for gene_a, gene_b in zip(parent_a, parent_b)]
    child_2 = [(1.0 - alpha) * gene_a + alpha * gene_b for gene_a, gene_b in zip(parent_a, parent_b)]
    return child_1, child_2


def gaussian_mutation(individual, rate, sigma, lo, hi, rng):
    """Gauss mutasyonu: her geni `rate` olasılıkla Normal(0, sigma) gürültüsüyle değiştirir.

    `sigma` büyük olursa keşif (exploration) artar ama iyi çözümler bozulabilir;
    `sigma` küçük olursa ince ayar (exploitation) yapılır.
    Sonuç her zaman [lo, hi] sınırları içine kırpılır (clamping).
    """
    mutated = []
    for gene in individual:
        if rng.random() < rate:
            perturbed = gene + rng.gauss(0, sigma)
            mutated.append(min(hi, max(lo, perturbed)))
        else:
            mutated.append(gene)
    return mutated


def run_ga(fitness_fn, init_fn, n_genes, pop_size=16, generations=10, tournament_k=3,
           cx_rate=0.9, mut_rate=0.3, mut_sigma=0.15, elite=2, lo=0.0, hi=3.0,
           repair=None, seed=0):
    """Genetik Algoritma ana döngüsü.

    Parametreler:
      fitness_fn  : Birey (ağırlık listesi) -> float maliyet (düşük = iyi)
      init_fn     : rng -> başlangıç bireyi üreten fonksiyon
      n_genes     : Kromozom uzunluğu (bizde 3 özellik -> 3 gen; ablation'da 2)
      pop_size    : Her nesildeki birey sayısı (ana deneyde 16)
      generations : Evrimleşecek nesil sayısı (ilk popülasyon + 8 nesil -> 16 * 9 = 144 çağrı)
      tournament_k: Turnuva boyutu (3)
      cx_rate     : Çaprazlama uygulanma olasılığı (0.9)
      mut_rate    : Her genin mutasyona uğrama olasılığı (0.3)
      mut_sigma   : Gauss mutasyon standart sapması (0.15)
      elite       : Doğrudan bir sonraki nesle kopyalanan en iyi birey sayısı (2)
      lo, hi      : Gen alt ve üst sınırları (kısıtsız: [0, 3], kısıtlı: [0, 1])
      repair      : Kısıtlı GA için onarım fonksiyonu (kısıtsızda kimlik fonksiyonu)
      seed        : Tekrarlanabilirlik için sabit rastgelelik tohumu

    Dönüş: (en_iyi_birey, en_iyi_fitness, yakınsama_geçmişi[(nesil, en_iyi, ortalama)], toplam_fitness_çağrısı)
    """
    # Global random yerine yerel Random(seed) kullanıyoruz; böylece her deney tekrarlanabilir olur.
    rng = random.Random(seed)
    repair_fn = repair or (lambda weights: weights)

    # 1. Başlangıç popülasyonunu oluştur (kısıtlı GA'da her birey simpleks üzerine çekilir).
    population = [repair_fn(init_fn(rng)) for _ in range(pop_size)]
    total_evals = 0
    history = []
    best_individual = None
    best_fitness = float("inf")

    # `generations + 1` tur: 0. nesil (başlangıç) dahil son nesle kadar değerlendirme yapılır.
    for generation in range(generations + 1):
        fitness_values = [fitness_fn(individual) for individual in population]
        total_evals += len(population)

        # Şu ana kadarki en iyi bireyi güncelle.
        for individual, fit_val in zip(population, fitness_values):
            if fit_val < best_fitness:
                best_individual = list(individual)
                best_fitness = fit_val

        mean_fitness = sum(fitness_values) / len(fitness_values)
        history.append((generation, best_fitness, mean_fitness))

        # Son nesle ulaştıysak yeni çocuk üretmeye gerek yok, döngüyü bitir.
        if generation == generations:
            break

        # 2. Elitizm: En iyi `elite` bireyi hiç bozmadan yeni nesle aktar (en iyi çözümün kaybolmasını önler).
        sorted_indices = sorted(range(len(population)), key=lambda idx: fitness_values[idx])
        next_population = [list(population[idx]) for idx in sorted_indices[:elite]]

        # 3. Yeni neslin geri kalanını seçilim, çaprazlama ve mutasyonla üret.
        while len(next_population) < pop_size:
            parent_1 = tournament(population, fitness_values, tournament_k, rng)
            parent_2 = tournament(population, fitness_values, tournament_k, rng)

            if rng.random() < cx_rate:
                child_1, child_2 = arithmetic_crossover(parent_1, parent_2, rng)
            else:
                child_1, child_2 = list(parent_1), list(parent_2)

            for child in (child_1, child_2):
                mutated_child = gaussian_mutation(child, mut_rate, mut_sigma, lo, hi, rng)
                # Mutasyon sonrası ağırlık toplamı 1'i aşmış olabilir; repair_fn burada tekrar düzeltir.
                next_population.append(repair_fn(mutated_child))

        population = next_population[:pop_size]

    return best_individual, best_fitness, history, total_evals
