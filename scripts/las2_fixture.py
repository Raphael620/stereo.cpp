"""Generate independent LAS2-S FP32 fixtures for the GGML graph tests."""
import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="LiteAnyStereo checkout")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights
    from core.submodule import build_correlation_volume
    torch.set_num_threads(4)
    m = build_model("las2", model_size="s").eval()
    ckpt = args.source / "checkpoints" / "LAS2_S.pth"
    load_model_weights(m, torch.load(ckpt, map_location="cpu", weights_only=True))

    def image(path):
        rgb = np.array(Image.open(path).convert("RGB"))
        if rgb.shape != (320, 512, 3):
            parser.error("use rectified 512x320 RGB images")
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].contiguous().float()

    def save(name, *tensors):
        with open(args.output / name, "wb") as file:
            for t in tensors:
                t.contiguous().numpy().astype("<f4", copy=False).tofile(file)

    args.output.mkdir(parents=True, exist_ok=True)
    left, right = image(args.left), image(args.right)
    l = m.normalize_image(left)
    features = m.fnet(l)
    b = m.fnet(m.normalize_image(right))[0]
    corr = build_correlation_volume(features[0], b, 48)
    save("corr.bin", features[0], b, corr)
    logits = m.cost_agg(corr, features)
    weights = m.refine_3(m.refine_2(m.refine_1(features[0]), m.stem_2(l)))
    save("decode.bin", logits, weights, m(left, right, test_mode=True))


if __name__ == "__main__":
    main()
