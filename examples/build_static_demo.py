"""Generate the static browser demo's scenarios with the tested Python engine."""

from __future__ import annotations

import json
from pathlib import Path

from examples.synthetic_demo import run_demo


CAPS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def build_scenarios() -> list[dict]:
    scenarios = []
    for cap in CAPS:
        result = run_demo(max_weight=cap)
        scenarios.append({
            "max_weight": cap,
            "train_days": result["train_days"],
            "holdout_days": result["holdout_days"],
            "weights": result["weights"],
            "train": result["train"],
            "holdout": result["holdout"],
            "curves": result["curves"],
        })
    return scenarios


def write_data(path: str | Path = "demo/data.js") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("window.SYNTHETIC_DEMO = " + json.dumps(build_scenarios(), separators=(",", ":")) + ";\n")
    return output


if __name__ == "__main__":
    print(f"Wrote {write_data()}")
