"""
Genetik programlama algoritmasının evrim sürecini yönetir.
Rastgele formüller oluşturur, bunları değerlendirir ve
seçilim, çaprazlama ve mutasyon işlemleriyle geliştirir.
"""

import json
import os
import random
import time

from gp_tree import Func, Terminal, Const, ramped_half_and_half, random_tree
from gp_fitness import fitness, TEST_NODE_LIMIT        
from evaluate import evaluate                        
from make_data import load_instances, DATA_DIR      


POP_SIZE = 60          
MAX_DEPTH = 7          
TOURNAMENT = 5        
P_CROSSOVER = 0.8     
P_MUTATION = 0.15      
ELITE = 2             

def _pick_node(rng, tree):
    """Rastgele alt ağaç seç. %90 ihtimalle iç düğüm (yaprak değiştirmek çok küçük bir
    değişiklik olurdu; iç düğüm seçmek daha anlamlı parçaları takas ettirir)."""
    nodes = tree.subtrees()
    funcs = [n for n in nodes if isinstance(n[2], Func)]
    if funcs and rng.random() < 0.9:
        return rng.choice(funcs)
    return rng.choice(nodes)


def _replace(root, parent, index, new):
    """Ağaçta 'parent'ın 'index'. çocuğunu 'new' ile değiştirir. parent yoksa kök değişiyor demektir."""
    if parent is None:          
        return new
    parent.children[index] = new
    return root


def crossover(rng, a, b):
    """ÇAPRAZLAMA: a'nın rastgele bir alt ağacını, b'nin rastgele bir alt ağacıyla değiştir.
    Böylece iki iyi formülün parçaları tek çocukta birleşir.
    Çocuk MAX_DEPTH'ten derinse atılır, yerine ebeveyn a'nın kopyası konur (bloat engeli)."""
    a2, b2 = a.copy(), b.copy()                 
    pa, ia, _ = _pick_node(rng, a2)
    _, _, nb = _pick_node(rng, b2)
    child = _replace(a2, pa, ia, nb)
    return child if child.depth() <= MAX_DEPTH else a.copy()


def mutate(rng, a):
    """MUTASYON: rastgele bir alt ağacı, yeni üretilmiş küçük (derinlik 2) rastgele bir ağaçla değiştir.
    Popülasyonda hiç olmayan yeni bir fikir sokabilen tek operatör budur."""
    a2 = a.copy()
    pa, ia, _ = _pick_node(rng, a2)
    child = _replace(a2, pa, ia, random_tree(rng, 2, "grow"))
    return child if child.depth() <= MAX_DEPTH else a.copy()


def tournament(rng, pop, fits):
    """TURNUVA SEÇİLİMİ: TOURNAMENT kadar rastgele formül seç, fitness'ı en düşük (en iyi) olanı döndür.
    İyiler daha sık ebeveyn olur ama kötülerin de küçük bir şansı vardır (çeşitlilik korunur)."""
    idx = rng.sample(range(len(pop)), TOURNAMENT)
    return pop[min(idx, key=lambda i: fits[i])]



def run_gp(seed, budget, train, verbose=True, pop_size=None):
    """Takımın ortak arayüzü:  run_gp(seed, budget)  (train ve pop_size burada ek parametre).
    seed     = rastgelelik tohumu: AYNI seed -> AYNI sonuç (tekrarlanabilirlik). Farklı seed = bağımsız deneme.
    budget   = toplam fitness değerlendirme sayısı = pop_size * tur sayısı (İLK POPÜLASYON DAHİL).
               Farklı yöntemleri (GA, GP, rastgele arama) eşit bütçeyle adil karşılaştırmak için.
               Takım kararı: 1 değerlendirme = bir adayın eğitim kümesinde bir kez değerlendirilmesi.
               Örnek: pop_size=16, budget=144 -> 9 tur (ilk popülasyon + 8 nesil).
    pop_size = popülasyon büyüklüğü (verilmezse POP_SIZE).
    Dönen: (en_iyi_ağaç, en_iyi_fitness, geçmiş_listesi)"""
    rng = random.Random(seed)
    pop_size = pop_size or POP_SIZE
    generations = max(1, budget // pop_size)
    pop = ramped_half_and_half(rng, pop_size, 2, 5)     
    cache = {}                                  
    history = []
    best_tree, best_fit = None, float("inf")
    t0 = time.time()

    for gen in range(generations):
        fits = []
        for t in pop:
            key = str(t)
            if key not in cache:
                cache[key] = fitness(t, train)
            fits.append(cache[key])

        # en iyiden kötüye sırala; "şimdiye kadarki en iyi"yi sakla
        order = sorted(range(len(pop)), key=lambda i: fits[i])
        if fits[order[0]] < best_fit:
            best_fit, best_tree = fits[order[0]], pop[order[0]].copy()
        history.append({"gen": gen, "best": fits[order[0]],
                        "mean": sum(fits) / len(fits), "best_size": pop[order[0]].size()})
        if verbose:
            print(f"nesil {gen:2d} | en iyi {fits[order[0]]:.3f} | ortalama {history[-1]['mean']:.3f} "
                  f"| boyut {pop[order[0]].size():2d} | {time.time() - t0:5.1f} sn")

        if gen == generations - 1:
            break
        # 3) ELİTİZM: en iyi ELITE formül aynen geçer
        new_pop = [pop[i].copy() for i in order[:ELITE]]
        # 4) ÜRET: kalan yerleri çaprazlama + mutasyonla doldur
        while len(new_pop) < pop_size:
            p1 = tournament(rng, pop, fits)
            if rng.random() < P_CROSSOVER:
                child = crossover(rng, p1, tournament(rng, pop, fits))
            else:
                child = p1.copy()
            if rng.random() < P_MUTATION:
                child = mutate(rng, child)
            new_pop.append(child)
        pop = new_pop

    return best_tree, best_fit, history



# Ağacı JSON olarak saklıyoruz ki başka biri (veya sonra biz) tekrar yükleyip kullanabilsin.
def tree_to_json(t):
    if isinstance(t, Terminal):
        return {"term": t.name}
    if isinstance(t, Const):
        return {"const": t.value}
    return {"op": t.op, "args": [tree_to_json(c) for c in t.children]}


def tree_from_json(d):
    if "term" in d:
        return Terminal(d["term"])
    if "const" in d:
        return Const(d["const"])
    return Func(d["op"], [tree_from_json(a) for a in d["args"]])


def save_tree(path, tree, fit, seed):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "fitness": fit, "expression": str(tree),
                   "tree": tree_to_json(tree)}, f, ensure_ascii=False, indent=2)


def load_tree(path):
    with open(path, encoding="utf-8") as f:
        return tree_from_json(json.load(f)["tree"])


def summarize(results):
    """Tahta başına sonuçları (evaluate çıktısı) ortalamaya çevirir.
    Anahtar adları Türkçe (run_seeds.py / plot_results.py aynı adları kullanıyor)."""
    n = len(results)
    return {"çözülen_oran": sum(r["solved"] for r in results) / n,
            "ort_açılan_düğüm": sum(r["nodes"] for r in results) / n,
            "optimal_oran": sum(r["optimal"] for r in results) / n,
            "ort_süre_sn": sum(r["time"] for r in results) / n}


def get_data():
    """Takımın ortak veri setini yükler: (train, test).
    train (100 tahta): evrim sırasında fitness hesabı için.
    test  (200 tahta): evrimde HİÇ görülmez; formül ezberlemiş mi, genelleyebiliyor mu ölçmek için.
    (val.json da var; hiperparametre ayarı için ayrılmış, biz şimdilik kullanmıyoruz.)
    Format: [{"state": tuple, "optimal": int}, ...]"""
    train = load_instances(os.path.join(DATA_DIR, "train.json"))
    test = load_instances(os.path.join(DATA_DIR, "test.json"))
    return train, test


if __name__ == "__main__":
    SEED = 0
    BUDGET = 1800           

    train, test = get_data()
    best, fit, hist = run_gp(SEED, BUDGET, train)

    print("\nEN İYİ FORMÜL:", best)
    print("fitness:", round(fit, 3), "| boyut:", best.size(), "| derinlik:", best.depth())
    save_tree(f"best_gp_seed{SEED}.json", best, fit, SEED)

    print("\nTEST bulmacaları (eğitimde hiç görülmeyenler):")
    adaylar = {"GP en iyi": best,
               "manhattan": Terminal("manhattan"),
               "2*manhattan": Func("*", [Const(2), Terminal("manhattan")])}
    for isim, h in adaylar.items():
        print(f"{isim:12s}", {k: round(v, 3) for k, v in summarize(evaluate(h, test, TEST_NODE_LIMIT)).items()})