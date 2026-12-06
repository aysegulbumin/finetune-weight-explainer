"""ft-inspect: list every tensor of a model, peek at values, plot one layer's histogram."""
import argparse
from pathlib import Path


def load_weights(model_dir):
    from safetensors.torch import load_file
    w = {}
    for f in sorted(Path(model_dir).expanduser().glob("*.safetensors")):  # handles sharded checkpoints
        w.update(load_file(str(f)))
    if not w:
        raise SystemExit(f"No .safetensors files in {model_dir}")
    return w


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ft-inspect", description=__doc__)
    ap.add_argument("model_dir", help="folder containing *.safetensors")
    ap.add_argument("--plot", help="tensor name to histogram (default: layer 0 q_proj)")
    ap.add_argument("--save", help="save the histogram to this PNG instead of opening a window")
    a = ap.parse_args(argv)

    w = load_weights(a.model_dir)
    for name, t in w.items():
        t = t.float()
        print(f"{name:60s} {str(tuple(t.shape)):20s} mean={t.mean():+.4f} std={t.std():.4f}")
    print(f"\nTotal tensors: {len(w)}  |  Total parameters: {sum(t.numel() for t in w.values()):,}")

    key = "lm_head.weight" if "lm_head.weight" in w else next((k for k in w if "embed_tokens" in k), next(iter(w)))
    print(f"\nFirst 5x8 values of {key}:")
    print(w[key][:5, :8])

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    name = a.plot or next((k for k in w if "layers.0.self_attn.q_proj.weight" in k), key)
    plt.hist(w[name].float().flatten().numpy(), bins=200)
    plt.title(name)
    plt.xlabel("weight value"); plt.ylabel("count")
    if a.save:
        plt.savefig(a.save, dpi=150, bbox_inches="tight"); print(f"Saved {a.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
