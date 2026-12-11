"""Write one manifest entry in the format used by the repository's JHTDB downloader."""

import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cube", help="Cube ID from data/cutouts.csv")
args = parser.parse_args()
with (Path(__file__).resolve().parents[1] / "data/cutouts.csv").open() as stream:
    record = next((row for row in csv.DictReader(stream) if row["cube"] == args.cube), None)
if record is None:
    parser.error("Unknown cube ID")
print(
    json.dumps(
        dict(
            dataset=record["dataset"],
            time_index=int(record["time_index"]),
            origin_native_0based=[int(record[k]) for k in ("x0", "y0", "z0")],
            side_points=int(record["side"]),
            block_points=int(record["block"]),
        ),
        indent=2,
    )
)
