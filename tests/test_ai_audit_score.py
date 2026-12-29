import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("ai_audit_score", Path(__file__).resolve().parents[1] / "analysis/ai_audit_score.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def row(i, ans, conf="high"):
    return {"card_id": f"audit_{i:02d}", "class": "X", "view": "link", "ai_answer": ans, "confidence": conf,
            "id_a": "X01", "id_b": "X02"}


def test_score_strata_and_disagreements():
    key = [row(1, "link"), row(2, "merge", "medium"), row(3, "none"), row(4, "no"), row(5, "later", "low"), row(6, "link")]
    ans = {f"audit_{i:02d}": {"answer": a} for i, a in enumerate(["yes", "no", "no", "unsure", "yes"], 1)}
    r = m.score(key, ans)
    assert r["agree"] == {"same_high": (1, 1), "same_medium": (0, 1), "none": (1, 1), "different": (0, 1), "overall": (2, 4)}
    assert r["unsure"] == {"yes": 1} and r["missing"] == ["audit_06"]
    assert [d["card_id"] for d in r["disagree"]] == ["audit_02", "audit_04"]


def test_wilson():
    assert m.wilson(8, 8) == pytest.approx((0.6756, 1.0), abs=1e-3)
    assert m.wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-3)


def test_main(tmp_path, capsys):
    (tmp_path / "k.csv").write_text("card_id,class,view,ai_answer,confidence,id_a,id_b\naudit_01,X,link,link,high,X01,X02\n")
    (tmp_path / "a.json").write_text(json.dumps({"audit_01": {"answer": "yes"}}))
    m.main(["--answers", str(tmp_path / "a.json"), "--key", str(tmp_path / "k.csv")])
    assert "1/1 = 1.000" in capsys.readouterr().out
