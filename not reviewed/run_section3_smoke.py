"""Small Section 3 protocol check; this is intentionally not a 100-replication run."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from section3_protocol import oracle_metrics, simulation_i, simulation_ii


def main() -> None:
    rows = []
    for zero_rate in (0.30, 0.70):
        for true_order in (1, 3):
            data = simulation_i(zero_rate, true_order, seed=20260903 + true_order)
            rows.append({"Scenario": data.name, "Type": "oracle_sanity_check", **data.truth, **oracle_metrics(data)})
    for rho in (0.0, 0.7):
        data = simulation_ii(rho, seed=20260930 + int(10 * rho))
        rows.append({"Scenario": data.name, "Type": "oracle_sanity_check", **data.truth, **oracle_metrics(data)})
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    excluded = {"pi", "prevalence_mean", "marginal_mean", "near_zero_probability"}
    flat_rows = [{key: value for key, value in row.items() if key not in excluded} for row in rows]
    destination = output / "smoke_summary.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        # Simulation I and II carry different scenario-specific truth fields
        # (e.g. true_order versus rho); retain their union rather than using
        # the first row's schema.
        fieldnames = sorted({key for row in flat_rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
