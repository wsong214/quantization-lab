import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from plot_pareto import plot


def test_plot_from_csv(tmp_path):
    csv_path = tmp_path / "results.csv"
    fields = [
        "status",
        "run_id",
        "weight_storage_mb",
        "tokens_per_sec",
        "task_acc",
        "perplexity",
    ]
    rows = [
        {
            "status": "measured",
            "run_id": "fp_baseline",
            "weight_storage_mb": 100,
            "tokens_per_sec": 10,
            "task_acc": 0.8,
            "perplexity": 12,
        },
        {
            "status": "measured",
            "run_id": "int4",
            "weight_storage_mb": 40,
            "tokens_per_sec": 8,
            "task_acc": 0.5,
            "perplexity": 20,
        },
        {
            "status": "not_measured",
            "run_id": "int8",
            "weight_storage_mb": "",
            "tokens_per_sec": "",
            "task_acc": "",
            "perplexity": "",
        },
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "pareto.png"
    plot(csv_path, out)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_unmeasured(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text("status,run_id\nnot_measured,int4\n", encoding="utf-8")
    out = tmp_path / "empty.png"
    plot(csv_path, out)
    assert out.exists()
