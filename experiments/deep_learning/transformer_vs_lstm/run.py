"""A small Transformer against an LSTM, predicting the next five closes.

    uv run python run.py reproduce
    uv run python run.py report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformer_vs_lstm.experiment import format_report, reproduce


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["reproduce", "report"])
    p.add_argument("--out", type=Path, default=Path("runs"))
    args = p.parse_args()

    results_file = args.out / "results.json"
    if args.cmd == "reproduce":
        args.out.mkdir(parents=True, exist_ok=True)
        results_file.write_text(json.dumps(reproduce(args.out), indent=2))
    elif not results_file.exists():
        results_file = Path("results/results.json")  # nothing run yet: show the published results
    report = format_report(json.loads(results_file.read_text()))
    (results_file.parent / "report.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
