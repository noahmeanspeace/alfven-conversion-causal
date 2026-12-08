import csv
import json
from pathlib import Path

import pytest

from src.response_certificate import enclosure


def test_published_scan_and_certificate():
    root=Path(__file__).resolve().parents[1]/"results"
    with (root/"power_scan.csv").open(encoding="utf-8") as source:
        rows=[{key:float(value) for key,value in row.items()}
              for row in csv.DictReader(source)]
    report=json.loads((root/"validation.json").read_text(encoding="utf-8"))
    assert len(rows)==report["scan_points"]==70
    assert all(r["independent_max_power_diff"]<1e-10 for r in rows)
    assert {-.000001,0.,.000001,1.}.issubset(r["gap"] for r in rows)
    for row in rows:
        outgoing=sum(row[key] for key in ["reflected_fast","transmitted_fast",
                     "converted_left","converted_right","particle_loss"])
        assert abs(row["incident"]-outgoing)<1e-10
        assert row["incident"]-outgoing==pytest.approx(row["residual"],abs=4e-16)
    center=next(r for r in rows if r["gap"]==0)
    assert center["converted_right"]==report["center"]["converted_right"]
    assert center["particle_loss"]==pytest.approx(.471778393406,abs=1e-10)
    assert json.loads((root/"response_certificate.json").read_text(encoding="utf-8"))==enclosure()

