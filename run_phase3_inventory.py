"""Deterministic Phase 3 inventory optimization and offline dashboard runner."""

import argparse

from src.phase3_dashboard import build_dashboard, serve
from src.phase3_inventory import export_tables, run_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Serve the offline dashboard on 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="Local port for --serve")
    args = parser.parse_args()

    result = run_simulation()
    table_paths = export_tables(result)
    dash_paths = build_dashboard()

    print("Phase 3 Inventory Optimization — synthetic operational assumptions")
    print("  L=3, R=1, starting stock=ceil(3*val trailing 28d mean), lost sales,")
    print("  h=$0.05/unit/day, b=$1.50/unit lost, K=$5.00/order (NOT real Walmart data)")
    print("\nPortfolio Summary (28-day leak-free replay, 50 items x 28 days x 3 policies):")
    print(result["policy_summary"].to_string(index=False))
    print("\nOutputs:")
    for path in list(table_paths.values()) + list(dash_paths.values()):
        print("  " + path)
    if args.serve:
        serve(port=args.port)


if __name__ == "__main__":
    main()
