import argparse
from importlib.resources import files
import json
from pathlib import Path
import sys

from temporal_ann.app.local import GraphSettings
from temporal_ann.benchmarks.runner import LOCAL_METHODS, METHODS, Settings, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="temporal-ann", description="Benchmark nearest-neighbor search inside time windows.")
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="Run the benchmark and write JSON results")
    benchmark.add_argument("--rows", type=int, default=12000, help="number of vectors per workload (default 12000)")
    benchmark.add_argument("--dimensions", type=int, default=48, help="vector dimensions (default 48)")
    benchmark.add_argument("--days", type=int, default=90, help="length of the synthetic timeline (default 90)")
    benchmark.add_argument("--queries", type=int, default=100, help="queries per window width (default 100)")
    benchmark.add_argument("--windows", type=float, nargs="+", default=[0.001, 0.01, 0.05, 0.25, 1])
    benchmark.add_argument("--drift", type=float, nargs="+", default=[0, 0.9], help="embedding drift strengths, 0 through 2")
    benchmark.add_argument("--k", type=int, default=10)
    benchmark.add_argument("--m", type=int, default=16)
    benchmark.add_argument("--ef-construction", type=int, default=100)
    benchmark.add_argument("--ef-search", type=int, default=64)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--overfetch", type=int, default=8, help="post-filter candidate count as a multiple of k")
    benchmark.add_argument("--bucket-hours", type=int, default=168)
    benchmark.add_argument("--methods", nargs="+", choices=METHODS, default=list(LOCAL_METHODS))
    benchmark.add_argument("--output", type=Path, default=Path("results/benchmark.json"))

    report = commands.add_parser("report", help="Render a standalone HTML dashboard from benchmark JSON")
    report.add_argument("results", type=Path)
    report.add_argument("--output", type=Path, default=Path("site/index.html"))
    return parser


def write_report(payload: dict, destination: Path) -> None:
    if payload.get("schema_version") != 1 or not payload.get("results"):
        raise ValueError("Expected benchmark JSON with schema_version 1 and at least one result.")
    template = files("temporal_ann.benchmarks").joinpath("dashboard.html").read_text(encoding="utf-8")
    data = json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__BENCHMARK_JSON__", data), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        try:
            write_report(json.loads(args.results.read_text(encoding="utf-8")), args.output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(args.output)
        return

    count_fields = ("rows", "dimensions", "days", "queries", "k", "ef_search", "overfetch", "bucket_hours")
    for field in count_fields:
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive.")
    if args.k > args.rows:
        parser.error("--k cannot exceed --rows.")
    if not 2 <= args.m <= 100 or not 2 * args.m <= args.ef_construction <= 1000:
        parser.error("Use 2 ≤ m ≤ 100 and 2 × m ≤ ef-construction ≤ 1000.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2^32−1.")
    if not all(0 < width <= 1 for width in args.windows):
        parser.error("--windows must contain fractions in (0, 1].")
    if not all(0 <= drift <= 2 for drift in args.drift):
        parser.error("--drift must contain strengths in [0, 2].")
    for field in ("methods", "windows", "drift"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f"--{field} contains duplicate values.")
    settings = Settings(
        rows=args.rows, dimensions=args.dimensions, days=args.days, queries=args.queries,
        windows=sorted(args.windows), drifts=sorted(args.drift), k=args.k,
        overfetch=args.overfetch, bucket_hours=args.bucket_hours, methods=args.methods,
        graph=GraphSettings(args.m, args.ef_construction, args.ef_search, args.seed),
    )

    try:
        payload = run(settings, progress=lambda message: print(message, file=sys.stderr, flush=True))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()
