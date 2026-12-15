"""The frozen protocol text must match the code it names (docs/confirmatory_protocol.md)."""
import inspect
import re
from pathlib import Path

from config.settings import PRESETS
from scripts.clean_gallery import clean

ROOT = Path(__file__).resolve().parent.parent
DOC = (ROOT / 'docs' / 'confirmatory_protocol.md').read_text()


def test_preset_table_matches_settings():
    for name, p in PRESETS.items():
        row = next(l for l in DOC.splitlines() if l.startswith(f'| {name} '))
        cells = [c.strip() for c in row.strip('|').split('|')]
        assert cells[1] == p['rule']
        assert float(cells[2]) == p['tau'] and float(cells[3]) == p['delta']
        assert float(cells[4]) == p['rho'] and int(cells[5]) == p['top_k']


def test_cleaning_defaults_match_script():
    d = {k: v.default for k, v in inspect.signature(clean).parameters.items()}
    for key in ('dup_thr', 'outlier_thr', 'max_per_id', 'mislabel_abs', 'mislabel_pct'):
        assert re.search(rf'{key} {d[key]:g}\b', DOC), key


def test_session_table_matches_track_cluster():
    from analysis.track_cluster import CLASSES
    for cls, sessions in CLASSES.items():
        enroll, tests = sessions[0], sessions[1:]
        row = next(l for l in DOC.splitlines() if l.startswith(f'| {cls} | '))
        assert enroll in row and all(t in row for t in tests)


def test_named_scripts_exist_or_are_todo():
    lines = DOC.splitlines()
    for n, line in enumerate(lines):
        todo = 'TODO' in ' '.join(lines[max(0, n - 3):n + 1])
        for path in re.findall(r'\b((?:scripts|analysis|tools)/[\w/]+\.py)', line):
            assert (ROOT / path).exists() or todo, (path, line)
        for mod in re.findall(r'-m (analysis\.\w+)', line):
            assert (ROOT / (mod.replace('.', '/') + '.py')).exists() or todo, (mod, line)
