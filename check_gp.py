# GP'nin bulduğu en iyi sezgiselleri (seed 0-4, 3 özellikli, eşit bütçeli deney)
# 181.440 çözülebilir durumun tamamında kontrol eder: h(state) <= optimal maliyet mi?
# GP ağaçları best_gp_seed*.json dosyalarından load_tree ile yüklenir.
# Beklenti: fitness admissibility'yi zorlamadığı için hiçbiri admissible olmaz
import glob

from gp import load_tree
from check_admissible import load_costs, check_admissible

costs = load_costs()
pattern = "sonuc_esit_3ozellik/best_gp_seed*.json"

# Her seed'in ağacını yükle, h(state) olarak çağır, ihlalleri say
for path in sorted(glob.glob(pattern)):
    h = load_tree(path)
    v, worst, ws = check_admissible(h, costs)
    durum = "ADMISSIBLE" if v == 0 else "ADMISSIBLE DEĞİL"
    print(f"{path[-18:]:18s} {durum} | ihlal: {v}/{len(costs)} | en büyük aşım: {worst}")