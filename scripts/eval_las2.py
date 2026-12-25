"""Compare stereo-cli disparities against per-scene reference and GT in pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def read_disparity(path):
    with path.open("rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError("expected single-channel PFM")
        w, h = map(int, f.readline().split())
        if float(f.readline()) != -1:
            raise ValueError("expected little-endian unit-scale PFM")
        pred = np.fromfile(f, "<f4").reshape(h, w)[::-1]
    if not np.isfinite(pred).all():
        raise ValueError("non-finite predictions")
    return pred.astype(np.float64)


def evaluate(pred, folder):
    ref, gt = [np.load(folder / filename, allow_pickle=False)
               for filename in ("ref.npy", "gt.npy")]
    if pred.shape != gt.shape or pred.shape != ref.shape or not np.isfinite(ref).all():
        raise ValueError(f"incompatible reference or ground truth in {folder}")
    valid = np.isfinite(gt) & (gt > 0)
    if not valid.any():
        raise ValueError(f"no valid ground truth in {folder}")
    delta = np.abs(pred - ref)
    err = np.abs(pred[valid] - gt[valid])
    return dict(valid_gt=int(valid.sum()), ref_mae_px=float(delta.mean()),
                ref_max_px=float(delta.max()), epe_px=float(err.mean()),
                bad1_pct=float((err > 1).mean() * 100), bad3_pct=float((err > 3).mean() * 100))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cli", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    scenes = json.loads((a.data / "manifest.json").read_text(encoding="utf-8-sig"))
    if not scenes:
        p.error("empty manifest")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, meta in scenes.items():
            folder = a.data / name
            pfm = Path(tmp) / "result.pfm"
            subprocess.run([str(a.cli.resolve()), "--device", a.device, "stereo",
                            "--model", a.model, "--threads", str(a.threads),
                            "--left", folder / "0.png", "--right", folder / "1.png",
                            "--pfm", pfm], check=True)
            pred = read_disparity(pfm)
            pfm.unlink()
            if list(pred.shape[::-1]) != meta["input_size"]:
                raise ValueError(f"manifest size mismatch for {name}")
            results[name] = evaluate(pred, folder)
    report = dict(requested_device=a.device, threads=a.threads,
                  model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                  scenes=results)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
