"""ft-alpha: WeightWatcher layer-quality (alpha) analysis of a single model.

Writes ww_details.csv and ww_alpha.png into the model folder (or --out).
Alpha guide: 2-6 is the healthy range; >6 suggests an under-trained layer, <2 possibly over-fit.
ft-compare reuses <base>/ww_details.csv if it exists.
"""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ft-alpha", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--out", help="output folder (default: the model folder)")
    ap.add_argument("--no-show", action="store_true", help="don't open a plot window")
    a = ap.parse_args(argv)

    import torch
    import weightwatcher as ww
    import matplotlib
    if a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import AutoModelForCausalLM

    model_dir = Path(a.model_dir).expanduser()
    out = Path(a.out).expanduser() if a.out else model_dir
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)

    watcher = ww.WeightWatcher(model=model)
    details = watcher.analyze()            # one row per layer; a few minutes on CPU
    details.to_csv(out / "ww_details.csv", index=False)

    print("\nSummary:", watcher.get_summary(details))
    cols = [c for c in ["layer_id", "name", "alpha", "log_norm", "log_spectral_norm"] if c in details.columns]
    print(details[cols].to_string(index=False))

    d = details.dropna(subset=["alpha"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].hist(d["alpha"], bins=40)
    ax[0].axvspan(2, 6, alpha=0.15, color="green", label="healthy 2-6")
    ax[0].set(title="Layer alpha distribution", xlabel="alpha", ylabel="# layers"); ax[0].legend()
    ax[1].scatter(range(len(d)), d["alpha"], s=12)
    ax[1].axhspan(2, 6, alpha=0.15, color="green")
    ax[1].set(title="Alpha by layer (input -> output)", xlabel="layer index", ylabel="alpha")
    plt.tight_layout()
    plt.savefig(out / "ww_alpha.png", dpi=150)
    print(f"\nSaved: {out / 'ww_alpha.png'} and {out / 'ww_details.csv'}")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
