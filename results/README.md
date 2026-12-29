# Results

`results.csv` is the table the plotting script reads.

- `status=measured` means the row came from an actual run of `scripts/run_lab.py`.
- `status=not_measured` means that condition was not run. Do not treat blank metric cells as zeros.

Regenerate the chart:

```bash
python scripts/plot_pareto.py --csv results/results.csv --out results/plots/pareto.png
```
