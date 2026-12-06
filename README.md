# finetune-weight-explainer

**Explain a fine-tune by looking only at its parameters.**
Give it an original (base) model and a fine-tuned version, and it produces an HTML report that answers, in plain language:

1. **How much** did each weight matrix change?
2. **Where** in the network: which layers, attention or MLP?
3. **How**: a narrow, low-rank edit (LoRA-like) or a broad rewrite?
4. **Reused or new**: did the fine-tune re-weight what the model already knew, or write into new directions?
5. **Layer quality before vs after**: [WeightWatcher](https://weightwatcher.ai/) alpha for every matrix.
6. **Which tokens moved**: the embedding rows that changed most, which hint at what the training data was about.

![example report](docs/example_report.png)
*Example report on a synthetic model with planted edits (rank-2 changes in `up_proj` of layers 3–5, plus 5 nudged tokens). The tool recovers all of them.*

## Quick start

```bash
pip install -r requirements.txt

# base model folder + fine-tuned folder (full fine-tune or LoRA adapter) or a Hugging Face repo id
python compare_models.py --base ~/qwen3-0.6b --finetuned <folder-or-org/repo>

open ~/qwen3-0.6b/comparison_<name>/report.html
```

Options: `--out FOLDER`, `--no-ww` (skip WeightWatcher, much faster), `--topk 16` (size of the "important directions" subspace).

Supported inputs:
- full fine-tunes saved as `*.safetensors` (sharded is fine)
- LoRA / PEFT adapters (`adapter_config.json`), merged automatically (`pip install peft`)
- Hugging Face repo ids, downloaded next to the base folder
- tied vs untied `lm_head`, and changed vocab size (compares the overlapping rows)

The original weights are never modified. Tensors are read one at a time, so memory use stays low.

## Other scripts

| script | what it does |
|---|---|
| `inspect_weights.py <model_dir>` | lists every tensor with its shape, mean and std, prints a slice of real values, plots one layer's histogram |
| `weightwatcher_analysis.py <model_dir>` | WeightWatcher alpha for every layer of one model → `ww_alpha.png`, `ww_details.csv` |
| `tests/make_synthetic_models.py` | builds a tiny base + fine-tuned pair with known edits, for checking the tool |
| `tests/make_synthetic_lora.py` | builds a rank-4 LoRA adapter on the synthetic base |

![Qwen3-0.6B alpha](docs/qwen3-0.6b_alpha.png)
*WeightWatcher alpha for Qwen3-0.6B. `q_proj`/`k_proj` sit low (median ≈ 3.5); `up_proj` sits high (median ≈ 9).*

## What the metrics mean

Fine-tuning turns every weight matrix **W** into **W + ΔW**. All metrics describe ΔW.

| metric | definition | how to read it |
|---|---|---|
| **relative change** | ‖ΔW‖ / ‖W‖ (Frobenius) | 0.01 = the matrix moved by 1% of its size. Shows *where* the fine-tune leaned. |
| **effective rank** | exp(entropy of ΔW's normalized squared singular values) | how many independent directions the edit uses. ≈ LoRA rank means a surgical edit; large means a broad rewrite. |
| **top-8 energy** | share of ‖ΔW‖² in its 8 largest singular directions | > 80% means a low-rank, targeted edit |
| **alignment** | share of ΔW's energy in W's top-k right singular vectors ÷ chance (k / n_in) | > 1: re-weights what the model already relied on; ≈ 1: new directions |
| **alpha** (WeightWatcher) | power-law exponent of the eigenvalue spectrum of WᵀW | lower = more learned structure; 2–6 healthy; newly < 2 may mean over-fitting |
| **token change** | ‖Δ row‖ of the embedding table | tokens the fine-tuning data used heavily or re-purposed |

How module types are usually interpreted:
- **Attention** (`q/k/v/o_proj`): *where to look*, i.e. routing, use of context, format following.
- **MLP** (`gate/up/down_proj`): *stored knowledge and features*.
- **Early → late layers**: surface and token features → abstract processing → output style and word choice.

> ⚠️ These are signals from the weights alone. They show where and how a model changed, not whether it got better. Pair the report with evaluation on real prompts.

## Outputs

`comparison_<name>/`
- `report.html`: the explained report (self-contained, charts embedded)
- `tensor_changes.csv`: every metric for every tensor
- `ww_base.csv`, `ww_finetuned.csv`: WeightWatcher results (cached, so re-runs are fast)
