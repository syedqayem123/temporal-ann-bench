"""Build the static playground and export the Python benchmark's demo data."""

import argparse
import json
from pathlib import Path
import shutil

from temporal_ann.app.data import make_workload

SOURCE = Path(__file__).resolve().parent
ROWS = 12_000
DIMENSIONS = 48
DURATION = 90 * 86_400
SEED = 42
QUERY_COUNT = 24


def build(output: Path) -> None:
    shutil.copytree(SOURCE / "public", output, dirs_exist_ok=True)
    package = SOURCE / "node_modules" / "hnswlib-wasm-static"
    vendor = output / "vendor"
    vendor.mkdir(exist_ok=True)
    for name in ("hnswlib.mjs", "hnswlib.wasm"):
        shutil.copyfile(package / "lib" / name, vendor / name)
    shutil.copyfile(package / "LICENSE.txt", vendor / "LICENSE.txt")

    data = output / "data"
    data.mkdir(exist_ok=True)
    manifest = {"rows": ROWS, "dimensions": DIMENSIONS, "duration": DURATION, "seed": SEED, "workloads": []}
    for key, drift in (("steady", 0), ("drifting", 0.9)):
        dataset, (queries,) = make_workload(ROWS, DIMENSIONS, DURATION, 100, [1 / DURATION], drift, SEED)
        queries = queries[:QUERY_COUNT]
        filename = f"{key}.bin"
        with (data / filename).open("wb") as bundle:
            bundle.write(dataset.timestamps.astype("<u4").tobytes())
            bundle.write(dataset.vectors.astype("<f4").tobytes())
            for query in queries:
                bundle.write(query.vector.astype("<f4").tobytes())
        manifest["workloads"].append({
            "id": key, "drift": drift, "file": filename, "anchors": [query.start for query in queries],
        })
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("site"))
    build(parser.parse_args().output)
