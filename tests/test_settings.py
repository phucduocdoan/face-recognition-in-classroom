import argparse

from analysis.replay import PRESETS as REPLAY_PRESETS
from config.settings import (
    PRESETS,
    RecognitionConfig,
    add_recognition_args,
    config_from_preset,
    recognition_config_from_args,
)


def parse(argv):
    parser = argparse.ArgumentParser()
    add_recognition_args(parser)
    return recognition_config_from_args(parser.parse_args(argv))


def test_defaults_unchanged_without_preset():
    assert parse([]) == RecognitionConfig()
    cfg = RecognitionConfig()
    assert (cfg.tau, cfg.delta, cfg.rho, cfg.top_k, cfg.n_min, cfg.min_gap) == (
        0.6,
        0.1,
        0.8,
        200,
        3,
        2.0,
    )
    assert cfg.rule == "B4" and cfg.skip_unaligned and cfg.align and not cfg.legacy


def test_paper_b2_preset_values():
    cfg = parse(["--preset", "paper_b2"])
    assert (cfg.tau, cfg.delta, cfg.rho, cfg.top_k, cfg.n_min, cfg.min_gap) == (
        0.62,
        0.20,
        0.8,
        200,
        1,
        0.0,
    )
    assert cfg == config_from_preset("paper_b2")


def test_explicit_option_overrides_preset_even_when_equal_to_default():
    cfg = parse(["--preset", "paper_b2", "--tau", "0.6", "--n_min", "3"])
    assert cfg.tau == 0.6 and cfg.n_min == 3 and cfg.delta == 0.20


def test_preset_b3_and_cli_rule():
    cfg = parse(["--preset", "paper_b3", "--d_min", "5"])
    assert cfg.rule == "B3" and cfg.d_min == 5.0
    cfg = parse(["--rule", "B3", "--d_min", "2.5"])
    assert cfg.rule == "B3" and cfg.d_min == 2.5 and cfg.tau == 0.6


def test_flags():
    assert parse(["--keep_unaligned"]).skip_unaligned is False
    assert parse(["--no_align"]).align is False
    assert parse(["--legacy"]).legacy is True


def test_replay_uses_the_same_presets():
    assert REPLAY_PRESETS is PRESETS
    assert set(PRESETS) == {"paper_b0", "paper_b1", "paper_b2", "paper_b3", "paper_b4", "conf_b4_n3",
                           "conf_b4_n3_vn", "conf_b2_vn"}
    assert {k: v for k, v in PRESETS["conf_b4_n3"].items() if k not in ("n_min", "min_gap")} == \
        {k: v for k, v in PRESETS["paper_b4"].items() if k not in ("n_min", "min_gap")}
    assert PRESETS["conf_b4_n3"]["n_min"] == 3 and PRESETS["conf_b4_n3"]["min_gap"] == 0.0
