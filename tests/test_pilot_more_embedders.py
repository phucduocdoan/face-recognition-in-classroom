import numpy as np
import pandas as pd
import pytest

from analysis import pilot_more_embedders as pm
from analysis.pilot_funnel import read_thresholds


def test_gallery_rows_drops_unmapped_and_unaligned_and_groups_by_clip():
    m = pd.DataFrame(dict(clip=["b", "a", "b", "a", None], row=[2, 0, 1, 5, np.nan], label=list("12345"),
                          mapped=[True, True, True, True, False], aligned=[1, 1, 1, 0, np.nan]))
    g = pm.gallery_rows(m)
    assert list(zip(g["clip"], g.row, g.label)) == [("b", 2, "1"), ("b", 1, "3"), ("a", 0, "2")]


def test_gallery_from_picks_rows_and_normalizes():
    gal = pd.DataFrame(dict(clip=["a", "a"], row=[7, 3], label=["x", "y"]))
    emb = {"a": (np.array([3, 7]), np.array([[0, 2], [3, 0]], np.float16))}
    vec, lab = pm.gallery_from(emb, gal)
    np.testing.assert_allclose(vec, [[1, 0], [0, 1]])
    assert lab.tolist() == ["x", "y"]


def test_thresholds_round_trip(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text(pm.thresholds_text({"B0": dict(tau=0.8), "B2": dict(tau=0.6, delta=0.2, rho=0.8)}))
    assert read_thresholds(f) == dict(tau=0.6, delta=0.2, rho=0.8, top_k=200, tau_b0=0.8)


def test_oracle_tau():
    s = np.array([0.9, 0.5, 0.7, 0.3])
    tau = pm.oracle_tau(s, 100, 0.02)  # 2 false accepts allowed
    assert (s >= tau).sum() == 2
    assert pm.oracle_tau(s, 1000, 0.01) == -1.0


@pytest.mark.parametrize("model", ["A", "D", "E", "Q", "E_adaface_ir101_webface12m", None])
def test_embed_refuses_stored_models(model):
    with pytest.raises(SystemExit):
        pm.check_new(model)
    with pytest.raises(SystemExit):
        pm.main(["embed"] + (["--model", model] if model else []))


def test_log_dir_of_a_is_the_extract_logs():
    assert pm.log_dir("A") == pm.ROOT / "downloads/logs" / pm.SESSION
