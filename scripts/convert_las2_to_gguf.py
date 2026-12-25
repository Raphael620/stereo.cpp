"""Convert the feed-forward LAS2-S checkpoint to the stereo.cpp F32 schema."""
import argparse
from pathlib import Path
import sys
import gguf
import torch
from torch.nn import ConvTranspose2d
from torch.nn.utils import fuse_conv_bn_eval


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="LiteAnyStereo checkout")
    parser.add_argument("output")
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights
    torch.set_num_threads(4)
    m = build_model("las2", model_size="s").eval()
    ckpt = args.source / "checkpoints" / "LAS2_S.pth"
    load_model_weights(m, torch.load(ckpt, map_location="cpu", weights_only=True))
    writer = gguf.GGUFWriter(args.output, "las2-s")
    writer.add_uint32("las2.version", 1)
    writer.add_uint32("las2.max_disp", 192)
    writer.add_name(ckpt.name)
    seen = set()

    def put(name, conv, bn=None):
        seen.add(id(conv))
        if bn is not None:
            conv = fuse_conv_bn_eval(conv, bn, transpose=isinstance(conv, ConvTranspose2d))
        bias = conv.bias if conv.bias is not None else torch.zeros(conv.out_channels)
        for key, t in ((".weight", conv.weight), (".bias", bias)):
            writer.add_tensor(name + key, t.detach().float().contiguous().numpy())

    def block(name, b):
        put(name + ".mix", b.spatial_mixing.partial_conv3)
        put(name + ".expand", b.mlp[0], b.mlp[1])
        put(name + ".reduce", b.mlp[3])

    def fpn(name, f):
        put(name + ".up", *f.deconv.block[:2])
        put(name + ".fuse", *f.conv.block[:2])

    b = m.fnet.backbone
    put("stem", b.patch_embed.proj, b.patch_embed.norm)
    for i, count in enumerate([1, 2, 8, 2]):
        stage = getattr(b, f"stages_{i}")
        if len(stage.blocks) != count:
            raise ValueError("unexpected FasterNet-T0 layout")
        if i:
            put(f"down{i}", stage.downsample.reduction, stage.downsample.norm)
        for j, layer in enumerate(stage.blocks):
            block(f"s{i}.{j}", layer)
    for i in [2, 3, 4]:
        fpn(f"fpn{i}", getattr(m.fnet, f"fpn_layer{i}"))
    put("feature", m.fnet.out_conv.block[0])
    a = m.cost_agg
    for i in [0, 2, 4]:
        for j, layer in enumerate(getattr(a, f"conv{i}")):
            block(f"agg{i}.{j}", layer.block)
        for name, conv in getattr(a, f"att{i}").named_children():
            put(f"att{i}.{name}", conv)
    for i in [1, 3]:
        layer = getattr(a, f"conv{i}")
        put(f"proj{i}", *layer.proj)
        block(f"agg{i}", layer.block)
    for i in [1, 2]:
        block(f"redir{i}", getattr(a, f"redir{i}").block)
        put(f"up{i}", *getattr(a, f"conv{7-i}"))
    for i in [0, 1]:
        put(f"ref{i}", m.refine_1[i].block[0])
        put(f"rgb{i}", *m.stem_2[i].block[:2])
    fpn("refine", m.refine_2)
    put("mask", m.refine_3.block[0])
    missing = [k for k, v in m.named_modules() if isinstance(v, (torch.nn.Conv2d, ConvTranspose2d))
               and id(v) not in seen]
    if missing:
        raise ValueError(f"unmapped convolutions {missing}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"LAS2-S {len(seen)} convolutions, F32, eval BatchNorm folded")


if __name__ == "__main__":
    main()
