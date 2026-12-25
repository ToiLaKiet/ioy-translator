"""Run E01 from a TOML config and write references, predictions and run metadata."""

import argparse
import tomllib
from pathlib import Path

from ioy_research.benchmarking.asr import run_e01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "output", type=Path,
        help="Run name under results/E01 or an explicit output path",
    )
    parser.add_argument("--split", choices=("test", "validation"))
    parser.add_argument("--mode", choices=("offline", "stream"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    with args.config.open("rb") as source:
        config = tomllib.load(source)
    run = config.setdefault("run", {})
    if args.split is not None:
        config["dataset"]["split"] = args.split
    if args.mode is not None:
        run["mode"] = args.mode
    if args.limit is not None:
        run["limit"] = args.limit
    output = args.output
    if len(output.parts) == 1 and output.name != ".." and not output.is_absolute():
        output = Path("results/E01") / output
    run_e01(config, output)


if __name__ == "__main__":
    main()
