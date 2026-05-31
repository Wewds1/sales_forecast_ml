"""Build the report figures from the saved model and dataset."""

from __future__ import annotations

from energy_ml_app.reporting import build_figures


def main() -> None:
    build_figures()
    print("Figures written to reports/figures/")


if __name__ == "__main__":
    main()

