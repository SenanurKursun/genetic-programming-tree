"""
GP tarafından oluşturulan formüllerin kalite puanını hesaplar.
Formülleri eğitim bulmacalarında dener.
Daha az düğüm açan, en kısa çözümü bulan ve daha küçük olan
formüller daha düşük fitness puanı alır.
"""

import math

from evaluate import evaluate          

NODE_LIMIT = 5000      
TEST_NODE_LIMIT = 5000 
GIVE_UP = 4.5          
SUBOPT_W = 10.0       
UNSOLVED_PENALTY = 5.0 
SIZE_W = 0.002         


def fitness(tree, train, node_limit=NODE_LIMIT):
    """Bir formülün kalite puanı. DÜŞÜK = İYİ.

    Her eğitim bulmacası için:
        puan = log10(1 + açılan_düğüm)                 # az düğüm açmak iyi (log: büyük sayılar bastırılır)
             + SUBOPT_W * (bulunan_yol - optimal)/optimal   # en kısa yoldan sapma cezası
        (çözemediyse sapma yerine UNSOLVED_PENALTY eklenir)
    Sonuç = bulmacaların ortalaması + SIZE_W * ağaç_boyutu.

    Formül daha ilk bulmacalarda umutsuz görünüyorsa kalanlar denenmeden bırakılır (hız).
    Bulmacalar Kişi 1'in formatında: {"state": ..., "optimal": ...}."""
    n = len(train)
    total = 0.0
    for i, inst in enumerate(train):
        r = evaluate(tree, [inst], node_limit)[0]   
        s = math.log10(1 + r["nodes"])
        if r["solved"]:
            s += SUBOPT_W * (r["cost"] - inst["optimal"]) / inst["optimal"]
        else:
            s += UNSOLVED_PENALTY
        total += s
        if total / n > GIVE_UP:
            # Formül umutsuz: kalan tahtaları denemeden bırak (HIZ için).
            # Puan = şimdiye kadar denenen tahtaların ORTALAMASI. Daha kötü formül daha erken elenir ->
            # daha yüksek puan alır; böylece umutsuz formüller kendi aralarında da sıralanabilir.
            # (Hepsine aynı sabit puanı verirsek ilk popülasyonda iyi formül yoksa evrim "düz zeminde"
            #  kalır, seçilimin ayırt edeceği bir şey olmaz ve arama rastgeleye döner.)
            return total / (i + 1) + SIZE_W * tree.size()
    return total / n + SIZE_W * tree.size()