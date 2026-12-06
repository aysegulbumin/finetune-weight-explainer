"""Inspect a model's weights: list every tensor, peek at values, plot one layer's histogram.

Usage:  python inspect_weights.py ~/qwen3-0.6b [tensor_name_to_plot]
"""
import sys
from pathlib import Path
from safetensors.torch import load_file
import matplotlib.pyplot as plt

model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "~/qwen3-0.6b").expanduser()
w = {}
for f in sorted(model_dir.glob("*.safetensors")):      # handles sharded checkpoints
    w.update(load_file(str(f)))

# List every tensor with its shape and basic stats
for name, t in w.items():
    t = t.float()
    print(f"{name:60s} {str(tuple(t.shape)):20s} mean={t.mean():+.4f} std={t.std():.4f}")
print(f"\nTotal tensors: {len(w)}  |  Total parameters: {sum(t.numel() for t in w.values()):,}")

# Peek at actual values
key = "lm_head.weight" if "lm_head.weight" in w else next(k for k in w if "embed_tokens" in k)
print(f"\nFirst 5x8 values of {key}:")
print(w[key][:5, :8])

# Histogram of one layer's weights
name = sys.argv[2] if len(sys.argv) > 2 else next(k for k in w if "layers.0.self_attn.q_proj.weight" in k)
t = w[name].float().flatten()
plt.hist(t.numpy(), bins=200)
plt.title(name)
plt.xlabel("weight value"); plt.ylabel("count")
plt.show()
