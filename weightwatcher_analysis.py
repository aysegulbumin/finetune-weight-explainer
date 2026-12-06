"""Run WeightWatcher on one model and plot layer quality (alpha).

Usage:  python weightwatcher_analysis.py ~/qwen3-0.6b
Writes ww_details.csv and ww_alpha.png into the model folder.
Alpha guide: 2-6 is the healthy range; >6 suggests an under-trained layer, <2 possibly over-fit.
(compare_models.py reuses ww_details.csv for the base model if it exists.)
"""
import sys
from pathlib import Path
import torch
import weightwatcher as ww
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM

model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "~/qwen3-0.6b").expanduser()
model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)

watcher = ww.WeightWatcher(model=model)
details = watcher.analyze()            # one row per layer; takes a few minutes on CPU
details.to_csv(model_dir / "ww_details.csv", index=False)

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
plt.savefig(model_dir / "ww_alpha.png", dpi=150)
print(f"\nSaved: {model_dir / 'ww_alpha.png'} and {model_dir / 'ww_details.csv'}")
plt.show()
