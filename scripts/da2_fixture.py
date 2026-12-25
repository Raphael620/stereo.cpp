"""Generate DA2-S relative depth and patch references using upstream PyTorch."""
import argparse
import torch
from da2_reference import fixed_input, load_da2_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--width", type=int, help="optional width in patches (<= grid)")
    parser.add_argument("--image", help="use upstream image2tensor instead of the synthetic grid")
    args = parser.parse_args()
    width = args.width if args.width is not None else args.grid
    if not 0 < width <= args.grid:
        parser.error("invalid patch grid")
    torch.set_num_threads(4)
    net = load_da2_model("vits", args.checkpoint)
    if args.image:
        import cv2
        image = cv2.imread(args.image)
        if image is None:
            parser.error("could not load input image")
        x = net.image2tensor(image)[0].cpu()
    else:
        x = torch.from_numpy(fixed_input(args.grid)[:, :, :width*14].copy())[None]
    taps = net.pretrained.get_intermediate_layers(x, [2, 5, 8, 11], return_class_token=True)
    layers = [tokens for tokens, cls in taps]
    # WAFT's DPT defaults to returning features before output_conv2.
    import inspect
    kwargs = {}
    if "return_intermediate" in inspect.signature(net.depth_head.forward).parameters:
        kwargs["return_intermediate"] = False
    depth = net.depth_head(taps, x.shape[-2]//14, x.shape[-1]//14, **kwargs).relu().squeeze(1)
    import struct
    with open(args.output, "wb") as f:
        f.write(struct.pack("<4sII", b"DA2S", *x.shape[-2:]))
        for tensor in (x, *layers, depth):
            tensor.contiguous().numpy().astype("<f4", copy=False).tofile(f)


if __name__ == "__main__":
    main()
