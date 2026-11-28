import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from fansent.privacy import scrub, find_pii, pseudonymise, suppress_small_cells


def test_scrub_removes_all_pii_kinds():
    t = "great win @bridge_lad_12 email kev7@example.com ring 07700 900123 see bit.ly/ab12cd"
    s = scrub(t)
    assert find_pii(s) == []
    for tag in ("<USER>", "<EMAIL>", "<PHONE>", "<URL>"):
        assert tag in s
    assert s.startswith("great win")


def test_scrub_keeps_scores_and_prices():
    t = "2-1 win, tickets £34, 3pm kick off, 46 games"
    assert scrub(t) == t


def test_pseudonymise_is_stable_keyed_and_case_insensitive():
    a = pseudonymise("Bridge_Lad_12", key=b"k1")
    assert a == pseudonymise("bridge_lad_12", key=b"k1")
    assert a != pseudonymise("bridge_lad_12", key=b"k2")
    assert "bridge" not in a


def test_small_cells_are_suppressed():
    df = pd.DataFrame({"n_users": [3, 50], "sentiment": [0.9, 0.1]})
    out = suppress_small_cells(df, "n_users", min_count=10)
    assert out.sentiment.isna().tolist() == [True, False]
    assert out.suppressed.tolist() == [True, False]
