import numpy as np
import pandas as pd
from scipy import stats as st

import stats as S


def test_mean_std_ci_scipy_ile_ayni():
    x = [10, 12, 11, 13, 9]
    r = S.mean_std_ci(x)
    lo, hi = st.t.interval(0.95, len(x) - 1, loc=np.mean(x), scale=st.sem(x))
    assert r["n"] == 5
    assert abs(r["mean"] - 11.0) < 1e-12
    assert abs(r["std"] - np.std(x, ddof=1)) < 1e-12      # örnek std (n-1)
    assert abs(r["ci_low"] - lo) < 1e-9 and abs(r["ci_high"] - hi) < 1e-9


def test_mean_std_ci_nan_ve_tek_deger():
    assert S.mean_std_ci([1.0, float("nan"), 3.0])["n"] == 2
    r = S.mean_std_ci([5.0])
    assert r["mean"] == 5.0 and np.isnan(r["std"]) and np.isnan(r["ci_low"])
    assert S.mean_std_ci([])["n"] == 0


def _boards():
    # 4 tahta: 3 çözüldü (2'si optimal), 1 çözülemedi (nodes = limit 100)
    rows = [("GA", 0, 0, True, 10, 20, 0.1, True),
            ("GA", 0, 1, True, 12, 40, 0.1, True),
            ("GA", 0, 2, True, 14, 60, 0.1, False),
            ("GA", 0, 3, False, None, 100, 0.1, False)]
    return pd.DataFrame(rows, columns=["method", "seed", "board_id", "solved", "cost", "nodes", "time", "optimal"])


def test_boards_to_seed_table_tanimlar():
    t = S.boards_to_seed_table(_boards()).iloc[0]
    assert t["method"] == "ga_unconstrained"
    assert t["test_mean_nodes"] == 55.0            # çözülemeyen dahil: (20+40+60+100)/4
    assert t["test_solved_ratio"] == 0.75
    assert t["test_optimal_ratio"] == 0.5          # tüm tahtalar üzerinden 2/4


def test_optimal_cozulenler_icinde():
    df = S._add_among_solved(S.boards_to_seed_table(_boards()))
    assert abs(df.iloc[0]["test_optimal_among_solved"] - 2 / 3) < 1e-12   # 2 optimal / 3 çözülen


def test_report_table_tek_seed_icin_std_yazmaz(tmp_path):
    p = tmp_path / "r.csv"
    _boards().to_csv(p, index=False)
    out = S.report_table([str(p)], out_path=None)
    assert "±" not in out.iloc[0]["Ort. düğüm"]