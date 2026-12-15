# Overnight brief (2026-12-15)

Repo /mnt/ssd/ding/face-recognition-in-classroom, branch paper-v4. Read CLAUDE.md, PROGRESS.md, DECISIONS.md and docs/confirmatory_protocol.md first.
Rules for every lane:
- .venv/bin/python; Python on CPU only (CUDA_VISIBLE_DEVICES=) unless your task says GPU.
- Do not touch extract.py, core/aligner.py, core/embedder.py, core/detector.py, downloads/logs, downloads/gallery while the extraction queue runs (check: pgrep -f run_extract).
- downloads/ is biometric: never send anywhere, never commit.
- Do not edit PROGRESS.md, DECISIONS.md, CLAUDE.md, docs/backlog.md; do not commit. Report back: files changed, commands run with results, and every decision you made alone (what, why, how to undo).
- Only edit the files your lane owns. Tests with synthetic fixtures in tests/. Run .venv/bin/python -m pytest tests at the end and report the count.
- docs/confirmatory_protocol.md: you may only replace the TODO markers for the items your lane implements (keep wording otherwise), and keep tests/test_confirmatory_protocol.py passing.
