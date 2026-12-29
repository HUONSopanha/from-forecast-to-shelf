"""Run the Phase 2 LightGBM global forecasting pipeline."""

import argparse

from src.phase2_lightgbm import INPUT, OUT, run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(INPUT), help="Processed Phase 1 CSV")
    parser.add_argument("--output-dir", default=str(OUT), help="Forecast and metric output directory")
    parser.add_argument("--n-jobs", type=int, default=2, help="LightGBM worker threads")
    args = parser.parse_args()
    result = run_pipeline(input_path=args.input, output_dir=args.output_dir, n_jobs=args.n_jobs)
    print(f"Selected validation model: {result['selected_model']}")
    print(result["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
