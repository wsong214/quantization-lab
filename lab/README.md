# Lab internals

This folder holds the pieces a visitor does not need first:

- `data/` — bundled fallback corpus, tiny reasoning/code sets, and stress prompts
- `tests/` — unit tests
- `requirements-gpu.txt` — optional GPU extras

Public run commands stay at the repo root:

```bash
python scripts/run_lab.py --device auto
python scripts/plot_pareto.py
pytest -q lab/tests
```
