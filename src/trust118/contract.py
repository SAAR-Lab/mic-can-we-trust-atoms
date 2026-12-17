"""Prediction CSV contract and the official evaluator.

Contract: one row per column with image_id, x, y (pixels, x = column), optional per-column
`confidence`, an `image_confidence` identical on every row of an image, and a `method` column;
an image without detections is one row with blank x and y.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

COLUMNS = ["image_id", "x", "y", "confidence", "image_confidence", "method"]


def write_predictions(path, rows):
    """rows: dicts with image_id, xy (N, 2), confidence (N,), image_confidence, method."""
    out = []
    for r in rows:
        xy = np.asarray(r["xy"], float).reshape(-1, 2)
        ic = float(r["image_confidence"])
        if not np.isfinite(ic):
            raise ValueError(f"image_confidence must be finite ({r['image_id']})")
        if not len(xy):
            out.append(dict(image_id=r["image_id"], x="", y="", confidence="",
                            image_confidence=round(ic, 6), method=r["method"]))
        for (x, y), c in zip(xy, np.asarray(r["confidence"], float)):
            # floor to 1e-3 px so that rounding can never push a point outside the image
            out.append(dict(image_id=r["image_id"], x=np.floor(x * 1000) / 1000,
                            y=np.floor(y * 1000) / 1000, confidence=round(float(c), 4),
                            image_confidence=round(ic, 6), method=r["method"]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out, columns=COLUMNS).to_csv(path, index=False)
    return path


def official_evaluate(ds_dir, pred_csv, out_dir, split="test", method=None):
    """Run `python -m atoms_challenge.cli evaluate` and return its summary.json."""
    cmd = [sys.executable, "-m", "atoms_challenge.cli", "evaluate", "--data", str(ds_dir),
           "--predictions", str(pred_csv), "--out", str(out_dir), "--split", split]
    if method:
        cmd += ["--method", method]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(config.STARTER / "src")]
                                        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads((Path(out_dir) / "summary.json").read_text())
