"""
ft-compare: explain a fine-tune in terms of its parameters.

Compares an original (base) model with a fine-tuned version of it, tensor by tensor,
and writes an HTML report with charts and plain-language explanations.

Usage
-----
  ft-compare --base ~/qwen3-0.6b --finetuned <folder OR huggingface/repo-id>

  # or from Python
  from finetune_explainer import compare_models
  report_path = compare_models('~/qwen3-0.6b', 'Qwen/Qwen3Guard-Gen-0.6B')

  # optional
  --out    FOLDER     where to write the report (default: <base>/comparison_<name>)
  --no-ww             skip WeightWatcher (much faster)
  --topk   16         size of the "important directions" subspace used for alignment

Works with
  * full fine-tunes (a folder with *.safetensors, sharded or not)
  * LoRA / PEFT adapters (folder with adapter_config.json; merged automatically, needs `pip install peft`)
  * a Hugging Face repo id (downloaded next to the base folder)

What it measures (all explained again inside the report)
  1. HOW MUCH each weight matrix changed     -> relative change ||dW|| / ||W||
  2. WHERE the change happened                -> by layer depth and by module type
  3. HOW the change is shaped                 -> effective rank of dW (low rank = narrow, LoRA-like edit)
  4. WHETHER it reused existing knowledge     -> alignment of dW with W's strongest input directions
  5. LAYER QUALITY before vs after            -> WeightWatcher alpha, base vs fine-tuned
  6. WHICH TOKENS moved                       -> token embeddings that changed most (hints at the training data)
"""
import argparse, base64, io, json, math, os, re, sys, html, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_grad_enabled(False)

MODULE_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODULE_ROLE = {
    "q_proj": "attention: what each token is looking for",
    "k_proj": "attention: what each token offers to be found by",
    "v_proj": "attention: the information passed along",
    "o_proj": "attention: mixes the attention result back in",
    "gate_proj": "MLP: decides which features switch on",
    "up_proj": "MLP: expands into a wide feature space",
    "down_proj": "MLP: compresses features back down",
}
COLORS = {"q_proj": "#2a78d6", "k_proj": "#7fb3f0", "v_proj": "#1aa39a", "o_proj": "#8a63d2",
          "gate_proj": "#e0902b", "up_proj": "#d4574e", "down_proj": "#a5701f"}


# ----------------------------------------------------------------------------- loading
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_model_dir(spec, base_dir):
    p = Path(os.path.expanduser(spec))
    if p.is_dir():
        return p.resolve()
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", spec):
        from huggingface_hub import snapshot_download
        target = base_dir.parent / spec.replace("/", "__")
        log(f"Downloading {spec} from Hugging Face into {target} ...")
        snapshot_download(spec, local_dir=str(target),
                          allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*"])
        return target.resolve()
    sys.exit(f"Could not find folder or Hugging Face repo: {spec}")


def maybe_merge_lora(ft_dir, base_dir, out_dir):
    if not (ft_dir / "adapter_config.json").exists():
        return ft_dir, False
    merged = out_dir / "merged_finetuned"
    if (merged / "config.json").exists():
        log(f"Using previously merged LoRA model in {merged}")
        return merged, True
    log("LoRA adapter detected -> merging it into the base model ...")
    try:
        from peft import PeftModel
    except ImportError:
        sys.exit("This is a LoRA adapter. Install peft first:  python -m pip install peft")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=torch.float32)
    m = PeftModel.from_pretrained(m, str(ft_dir)).merge_and_unload()
    m.save_pretrained(str(merged))
    del m
    return merged, True


class TensorStore:
    """Lazily reads tensors from all *.safetensors files in a folder (handles shards)."""
    def __init__(self, folder):
        self.where = {}
        files = sorted(Path(folder).glob("*.safetensors"))
        if not files:
            sys.exit(f"No .safetensors files in {folder}")
        self.handles = [safe_open(str(f), framework="pt") for f in files]
        for h in self.handles:
            for k in h.keys():
                self.where[k] = h

    def keys(self):
        return list(self.where.keys())

    def get(self, name):
        return self.where[name].get_tensor(name).to(torch.float32)


def parse_name(name):
    m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight$", name)
    if m:
        return int(m.group(1)), m.group(2), m.group(3)
    m = re.search(r"layers\.(\d+)\.(\w+)\.weight$", name)  # layer norms
    if m:
        return int(m.group(1)), "norm", m.group(2)
    if "embed_tokens" in name:
        return None, "embedding", "embed_tokens"
    if "lm_head" in name:
        return None, "embedding", "lm_head"
    return None, "other", name.split(".")[-2] if "." in name else name


# ----------------------------------------------------------------------------- metrics
def delta_spectrum(dW):
    """Singular values of dW via the smaller Gram matrix (cheap even for the vocab matrix)."""
    g = dW.T @ dW if dW.shape[0] >= dW.shape[1] else dW @ dW.T
    ev = torch.linalg.eigvalsh(g.double()).clamp_min(0).flip(0)
    return ev.sqrt().float()


def matrix_metrics(W, Wf, topk):
    dW = Wf - W
    nW, nd = W.norm().item(), dW.norm().item()
    out = {"norm_base": nW, "norm_delta": nd, "rel_change": nd / (nW + 1e-12),
           "cosine": torch.nn.functional.cosine_similarity(W.flatten(), Wf.flatten(), dim=0).item(),
           "frac_params_changed": (dW.abs() > 1e-6 * (W.abs().mean() + 1e-12)).float().mean().item()}
    if W.ndim != 2 or nd == 0:
        out.update(eff_rank=np.nan, energy_top8=np.nan, align_ratio=np.nan)
        return out
    s = delta_spectrum(dW)
    p = (s ** 2) / (s ** 2).sum()
    p = p[p > 0]
    out["eff_rank"] = math.exp(-(p * p.log()).sum().item())          # how many directions the edit uses
    out["energy_top8"] = ((s[:8] ** 2).sum() / (s ** 2).sum()).item()  # share of the edit in its top 8 directions
    # alignment: share of the edit that lands on W's strongest *input* directions, vs. random chance
    k = min(topk, min(W.shape) - 1)
    _, _, V = torch.svd_lowrank(W, q=k + 8, niter=4)
    Vk = V[:, :k]
    frac = ((dW @ Vk).norm() ** 2 / nd ** 2).item()
    out["align_ratio"] = frac / (k / W.shape[1])
    return out


def run_weightwatcher(model_dir, cache_csv):
    if cache_csv.exists():
        log(f"Reusing WeightWatcher results: {cache_csv}")
        return pd.read_csv(cache_csv)
    import weightwatcher as ww
    from transformers import AutoModelForCausalLM
    log(f"WeightWatcher on {model_dir} (a few minutes) ...")
    m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    d = ww.WeightWatcher(model=m).analyze()
    del m
    d.to_csv(cache_csv, index=False)
    return d


# ----------------------------------------------------------------------------- plotting helpers
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def heatmap(df, value, title, cbar, cmap="viridis", fmt="{:.3f}", center=None):
    piv = df.pivot_table(index="layer", columns="module", values=value).reindex(columns=MODULE_ORDER)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(piv))))
    data = piv.values
    if center is not None:
        lim = np.nanmax(np.abs(data - center)) or 1
        im = ax.imshow(data, aspect="auto", cmap="RdBu_r", vmin=center - lim, vmax=center + lim)
    else:
        im = ax.imshow(data, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(piv.index)), [f"layer {i}" for i in piv.index], fontsize=7)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar, fraction=0.04)
    return fig_to_b64(fig)


def by_depth(df, value, title, ylabel, ref=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    for mod in MODULE_ORDER:
        s = df[df.module == mod].sort_values("layer")
        if len(s):
            ax.plot(s.layer, s[value], marker="o", ms=3, lw=1.5, label=mod, color=COLORS[mod])
    if ref is not None:
        ax.axhline(ref, color="grey", ls="--", lw=1)
    ax.set(title=title, xlabel="layer (input → output)", ylabel=ylabel)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=.25)
    return fig_to_b64(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="ft-compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="original model folder")
    ap.add_argument("--finetuned", required=True, help="fine-tuned folder, LoRA adapter folder, or HF repo id")
    ap.add_argument("--out", help="report folder (default: <base>/comparison_<name>)")
    ap.add_argument("--no-ww", action="store_true", help="skip WeightWatcher (faster)")
    ap.add_argument("--topk", type=int, default=16, help="size of the 'important directions' subspace")
    a = ap.parse_args(argv)
    compare_models(a.base, a.finetuned, out=a.out, weightwatcher=not a.no_ww, topk=a.topk)


def compare_models(base, finetuned, out=None, weightwatcher=True, topk=16):
    """Compare a base and a fine-tuned model. Returns the path to report.html."""
    base_dir = Path(os.path.expanduser(str(base))).resolve()
    ft_dir = resolve_model_dir(str(finetuned), base_dir)
    ft_name = ft_dir.name
    out = Path(os.path.expanduser(str(out))) if out else base_dir / f"comparison_{ft_name}"
    out.mkdir(parents=True, exist_ok=True)
    ft_dir, was_lora = maybe_merge_lora(ft_dir, base_dir, out)

    B, F = TensorStore(base_dir), TensorStore(ft_dir)
    bk, fk = set(B.keys()), set(F.keys())
    alias = {}
    # tied embeddings: one side may store lm_head, the other not
    for missing_side, other in ((fk, bk), (bk, fk)):
        for k in other - missing_side:
            if k.endswith("lm_head.weight"):
                emb = next((x for x in missing_side if x.endswith("embed_tokens.weight")), None)
                if emb:
                    alias[k] = emb
    names = sorted(bk & fk) + [k for k in alias if k in bk]
    only_b, only_f = sorted(bk - fk - set(alias)), sorted(fk - bk - set(alias))
    log(f"{len(names)} matching tensors  |  only in base: {len(only_b)}  |  only in fine-tuned: {len(only_f)}")

    rows, emb_info = [], None
    for i, n in enumerate(names):
        W = B.get(n)
        Wf = F.get(n if n in fk else alias[n])
        layer, block, module = parse_name(n)
        if W.shape != Wf.shape:
            if block == "embedding" and W.shape[1:] == Wf.shape[1:]:
                r = min(W.shape[0], Wf.shape[0])
                log(f"{n}: vocab size changed {W.shape[0]} -> {Wf.shape[0]}; comparing first {r} rows")
                W, Wf = W[:r], Wf[:r]
            else:
                log(f"skip {n}: shape {tuple(W.shape)} vs {tuple(Wf.shape)}")
                continue
        m = matrix_metrics(W, Wf, topk)
        rows.append(dict(name=n, layer=layer, block=block, module=module, shape=str(tuple(W.shape)),
                         params=W.numel(), **m))
        if module == "embed_tokens" and emb_info is None:
            d = (Wf - W).norm(dim=1)
            emb_info = (d / (W.norm(dim=1) + 1e-8)).numpy(), d.numpy()
        if (i + 1) % 25 == 0 or i + 1 == len(names):
            log(f"  analysed {i + 1}/{len(names)} tensors")
        del W, Wf

    df = pd.DataFrame(rows)
    df.to_csv(out / "tensor_changes.csv", index=False)
    mats = df[df.block.isin(["self_attn", "mlp"])].copy()
    mats["layer"] = mats.layer.astype(int)
    n_layers = int(mats.layer.max()) + 1 if len(mats) else 0

    # ---------------- WeightWatcher
    ww_df = None
    if weightwatcher:
        try:
            base_cache = base_dir / "ww_details.csv"
            wb = run_weightwatcher(base_dir, base_cache if base_cache.exists() else out / "ww_base.csv")
            wf = run_weightwatcher(ft_dir, out / "ww_finetuned.csv")
            key = "longname" if "longname" in wb.columns else "name"
            ww_df = wb[[key, "alpha"]].merge(wf[[key, "alpha"]], on=key, suffixes=("_base", "_ft"))
            ww_df["name"] = ww_df[key].astype(str) + ".weight"
            ww_df["d_alpha"] = ww_df.alpha_ft - ww_df.alpha_base
            mats = mats.merge(ww_df[["name", "alpha_base", "alpha_ft", "d_alpha"]], on="name", how="left")
            df = df.merge(ww_df[["name", "alpha_base", "alpha_ft", "d_alpha"]], on="name", how="left")
            df.to_csv(out / "tensor_changes.csv", index=False)
        except Exception as e:  # never let WW kill the report
            log(f"WeightWatcher step failed ({e}); continuing without it")
            ww_df = None

    # ---------------- token embeddings
    tok_rows = []
    if emb_info is not None:
        rel, absd = emb_info
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
            dec = lambda i: tk.decode([int(i)])
        except Exception:
            dec = lambda i: f"<id {i}>"
        for i in np.argsort(-absd)[:40]:
            if absd[i] <= 0:
                break
            tok_rows.append((int(i), dec(i), float(absd[i]), float(rel[i])))
    # ---------------- findings + report
    build_report(out, df, mats, ww_df, tok_rows, emb_info, n_layers, base_dir, ft_dir, was_lora,
                 only_b, only_f, topk)
    log(f"Done. Open the report:\n    open '{out / 'report.html'}'")
    return out / "report.html"


# ----------------------------------------------------------------------------- report
def pct(x):
    return f"{100 * x:.1f}%"


def findings(df, mats, ww_df, tok_rows, emb_info, n_layers, was_lora):
    F = []
    tot = math.sqrt((df.norm_delta ** 2).sum() / (df.norm_base ** 2).sum())
    unchanged = df[df.norm_delta == 0]
    F.append(f"<b>Overall size of the change:</b> the fine-tune moved the weights by {pct(tot)} of their total size. "
             + ("That is a light touch: the model is still mostly the original. " if tot < 0.02 else
                "That is a moderate change. " if tot < 0.10 else "That is a heavy change. Large parts of the model were rewritten. "))
    if len(unchanged):
        F.append(f"<b>Frozen parts:</b> {len(unchanged)} of {len(df)} tensors are exactly identical "
                 f"({', '.join(sorted(unchanged.module.astype(str).unique())[:8])}). These were probably frozen during training"
                 + (" or were not LoRA targets." if was_lora else "."))
    if len(mats) and mats.norm_delta.sum() > 0:
        e = (mats.norm_delta ** 2)
        att = e[mats.block == "self_attn"].sum() / e.sum()
        F.append(f"<b>Attention vs MLP:</b> {pct(att)} of the change energy is in attention and {pct(1 - att)} is in the MLP blocks. "
                 + ("Attention changes suggest the model learned <i>where to look</i> differently (routing, format, context use). "
                    if att > 0.6 else "MLP changes suggest the model mostly learned or adjusted <i>stored knowledge and features</i>. "
                    if att < 0.4 else "Both routing (attention) and knowledge (MLP) were adjusted. "))
        bym = mats.groupby("module").rel_change.median().reindex(MODULE_ORDER).dropna()
        F.append(f"<b>Most-edited module type:</b> <code>{bym.idxmax()}</code> ({MODULE_ROLE.get(bym.idxmax(), '')}), "
                 f"median change {pct(bym.max())}; least edited: <code>{bym.idxmin()}</code> ({pct(bym.min())}).")
        byl = mats.groupby("layer").rel_change.mean()
        thirds = np.array_split(byl.values, 3)
        names3 = ["early (close to the input)", "middle", "late (close to the output)"]
        j = int(np.argmax([t.mean() for t in thirds]))
        F.append(f"<b>Where in depth:</b> layers {', '.join(map(str, byl.nlargest(3).index))} changed the most; "
                 f"overall the <b>{names3[j]}</b> layers changed most. "
                 + ["Early layers handle surface features such as tokens, spelling and syntax.",
                    "Middle layers are thought to hold much of the abstract and factual processing.",
                    "Late layers shape the output: style, format and which words get chosen."][j])
        ch = mats[mats.norm_delta > 0]
        w = ch.norm_delta ** 2 / (ch.norm_delta ** 2).sum()          # weight by how much each matrix changed
        er = float((ch.eff_rank * w).sum())
        e8 = float((ch.energy_top8 * w).sum())
        F.append(f"<b>Shape of the edit:</b> weighted by size, a matrix change spreads over about {er:.0f} directions "
                 f"(effective rank), with {pct(e8)} of it in just the top 8. "
                 + ("That is very <b>low-rank</b>: a narrow, targeted edit like LoRA. The fine-tune added a few specific behaviours rather than rewriting general ability. "
                    if e8 > 0.8 else "That is <b>high-rank</b>: a broad, diffuse change spread over many directions, typical of full fine-tuning on varied data. "
                    if e8 < 0.3 else "That is in between: a few dominant directions plus a broad tail of smaller adjustments. "))
        # hotspot = low-rank edit carrying an above-average share of the total change
        lowr = ch[(ch.energy_top8 > 0.8) & (w >= min(1.0, 1.5 / len(ch)) - 1e-9)].sort_values("norm_delta", ascending=False)
        if len(lowr):
            F.append(f"<b>Targeted hotspots:</b> {len(lowr)} matrices got a large, low-rank edit (≥80% of their change in ≤8 directions): "
                     + ", ".join(f"<code>L{int(r.layer)}.{r.module}</code> (rank≈{r.eff_rank:.0f})" for _, r in lowr.head(10).iterrows())
                     + ". These are the clearest candidates for <i>where the new behaviour lives</i>.")
        ar = float((ch.align_ratio * w).sum())
        F.append(f"<b>Reused vs new directions:</b> the edits land on the base model's strongest input directions "
                 f"{ar:.1f}× more than chance would. "
                 + ("The fine-tune mostly <b>amplified or re-weighted what the model already knew</b>. "
                    if ar > 2 else "The fine-tune mostly <b>wrote into new directions</b> the base model used little. "
                    if ar < 1.3 else "The fine-tune both reused existing directions and added some new ones. "))
    if ww_df is not None and len(ww_df):
        d = ww_df.d_alpha
        F.append(f"<b>Layer quality (WeightWatcher alpha):</b> alpha went down (more learned structure) in {(d < -0.05).sum()} matrices "
                 f"and up in {(d > 0.05).sum()}. Median alpha moved {ww_df.alpha_base.median():.2f} → {ww_df.alpha_ft.median():.2f}. "
                 + (f"Watch out: {newlow} matrices dropped below alpha 2 after fine-tuning, a possible sign of over-fitting. "
                    if (newlow := int(((ww_df.alpha_ft < 2) & (ww_df.alpha_base >= 2)).sum())) > 0
                    else "No matrix newly dropped below 2, so there is no obvious sign of over-fitting. "))
        big = ww_df.reindex(ww_df.d_alpha.abs().sort_values(ascending=False).index).head(3)
        F.append("<b>Biggest alpha moves:</b> " + ", ".join(
            f"<code>{html.escape(str(r['name']).replace('model.layers.', 'L').replace('.weight', ''))}</code> "
            f"{r.alpha_base:.2f}→{r.alpha_ft:.2f}" for _, r in big.iterrows()) + ".")
    if tok_rows:
        toks = ", ".join(f"<code>{html.escape(repr(t[1]))}</code>" for t in tok_rows[:15])
        nch = int((emb_info[1] > 1e-6).sum())
        F.append(f"<b>Token embeddings:</b> {nch:,} of {len(emb_info[1]):,} vocabulary rows changed "
                 f"({100 * nch / len(emb_info[1]):.2f}%). "
                 f"The most-moved tokens are {toks}. These usually point to what the training data was about.")
    return F


EXPLAIN = {
    "rel": "Each weight matrix W got replaced by W + ΔW. <b>Relative change</b> = size of ΔW ÷ size of W. "
           "0.01 means a matrix moved by 1% of its size. Brighter cells = parts of the network the fine-tune leaned on.",
    "depth": "The same numbers drawn as lines from input (left) to output (right), so you can see if the fine-tune touched "
             "early layers (surface features), middle layers (abstract processing) or late layers (output style and word choice).",
    "rank": "Every change ΔW can be split into independent <i>directions</i>. <b>Effective rank</b> counts how many directions "
            "carry the change. A small number means a narrow, surgical edit (one new skill or style). A large number means a broad rewrite.",
    "align": "Each matrix has a few <i>input directions it is most sensitive to</i>: its strongest learned patterns. "
             "<b>Alignment</b> shows whether ΔW pushes on those same patterns (value &gt; 1: re-weighting existing knowledge) "
             "or on directions the model barely used (≈ 1: new capacity). The dashed line at 1 is random chance.",
    "alpha": "Alpha from WeightWatcher (lower = more learned structure; 2–6 is healthy). Each dot is one matrix: "
             "below the diagonal means it gained structure after fine-tuning, above means it lost some.",
    "dalpha": "Change in alpha per layer and module. Blue = alpha went down (more structure), red = alpha went up.",
    "tokens": "Rows of the embedding table are the model's vectors for each token. The rows that moved most show which "
              "words the fine-tuning data used heavily or which ones got new meaning.",
    "top": "The individual matrices with the largest relative change.",
}


def build_report(out, df, mats, ww_df, tok_rows, emb_info, n_layers, base_dir, ft_dir, was_lora, only_b, only_f, topk):
    secs = []

    def sec(title, key, img=None, extra=""):
        s = f"<section><h2>{title}</h2><div class='explain'>{EXPLAIN[key]}</div>"
        if img:
            s += f"<img src='data:image/png;base64,{img}'/>"
        secs.append(s + extra + "</section>")

    if len(mats):
        sec("1 · How much did each part change?", "rel",
            heatmap(mats, "rel_change", "Relative change per matrix", "‖ΔW‖ / ‖W‖", cmap="magma"))
        sec("2 · Where in the network?", "depth",
            by_depth(mats, "rel_change", "Relative change by depth", "‖ΔW‖ / ‖W‖"))
        sec("3 · Narrow edit or broad rewrite?", "rank",
            heatmap(mats, "eff_rank", "Effective rank of ΔW (directions used)", "directions", cmap="viridis"))
        sec("4 · Re-weighting old knowledge or adding new?", "align",
            by_depth(mats, "align_ratio", f"Alignment of ΔW with W's top-{topk} input directions", "× chance", ref=1.0))
    if ww_df is not None and len(ww_df) and len(mats):
        fig, ax = plt.subplots(figsize=(6, 6))
        for mod in MODULE_ORDER:
            s = mats[mats.module == mod]
            ax.scatter(s.alpha_base, s.alpha_ft, s=16, label=mod, color=COLORS[mod])
        lim = [min(mats.alpha_base.min(), mats.alpha_ft.min()) - .3, max(mats.alpha_base.max(), mats.alpha_ft.max()) + .3]
        ax.plot(lim, lim, "k--", lw=1)
        ax.axhspan(2, 6, color="green", alpha=.07)
        ax.set(xlim=lim, ylim=lim, xlabel="alpha (original)", ylabel="alpha (fine-tuned)", title="WeightWatcher alpha: before vs after")
        ax.legend(fontsize=8, frameon=False)
        sec("5 · Did layer quality change?", "alpha", fig_to_b64(fig))
        sec("6 · Alpha change map", "dalpha",
            heatmap(mats, "d_alpha", "Δ alpha (fine-tuned − original)", "Δ alpha", center=0.0))
    if tok_rows:
        t = "".join(f"<tr><td>{i}</td><td><code>{html.escape(repr(s))}</code></td><td>{a:.4f}</td><td>{pct(r)}</td></tr>"
                    for i, s, a, r in tok_rows[:30])
        sec("7 · Which tokens moved?", "tokens",
            extra=f"<table><tr><th>id</th><th>token</th><th>‖Δ‖</th><th>relative</th></tr>{t}</table>")
    top = df.sort_values("rel_change", ascending=False).head(15)
    t = "".join(f"<tr><td><code>{r['name']}</code></td><td>{r['shape']}</td><td>{pct(r['rel_change'])}</td>"
                f"<td>{'' if pd.isna(r.get('eff_rank')) else f'{r.eff_rank:.1f}'}</td></tr>" for _, r in top.iterrows())
    sec("8 · Most-changed matrices", "top",
        extra=f"<table><tr><th>tensor</th><th>shape</th><th>change</th><th>eff. rank</th></tr>{t}</table>")

    F = findings(df, mats, ww_df, tok_rows, emb_info, n_layers, was_lora)
    notes = ""
    if only_b or only_f:
        notes = (f"<p class='note'>Tensors only in original: {len(only_b)} · only in fine-tuned: {len(only_f)} "
                 f"(e.g. {html.escape(', '.join((only_b + only_f)[:4]))}). These were not compared.</p>")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Fine-tune explained: {html.escape(ft_dir.name)}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#1d1d1f;line-height:1.55}}
h1{{font-size:26px;margin-bottom:4px}} h2{{font-size:19px;margin-top:0}} .sub{{color:#666}}
section{{border-top:1px solid #e5e5e5;padding:22px 0}}
.explain{{background:#f5f7fa;border-left:4px solid #2a78d6;padding:10px 14px;margin:8px 0 14px;font-size:14.5px}}
.findings li{{margin:8px 0}} img{{max-width:100%}}
table{{border-collapse:collapse;font-size:13.5px;width:100%}} td,th{{border-bottom:1px solid #eee;padding:5px 8px;text-align:left}}
code{{background:#f0f0f3;padding:1px 4px;border-radius:3px;font-size:12.5px}} .note{{color:#777;font-size:13px}}
.glossary dt{{font-weight:600;margin-top:8px}}
</style></head><body>
<h1>What did fine-tuning change?</h1>
<div class="sub">Original: <code>{html.escape(str(base_dir))}</code><br>Fine-tuned: <code>{html.escape(str(ft_dir))}</code>
{' (LoRA adapter, merged)' if was_lora else ''} · {len(df)} tensors compared</div>
<section><h2>Key findings</h2><ul class="findings">{''.join(f'<li>{x}</li>' for x in F)}</ul>{notes}
<p class="note">These are signals from the weights alone. They tell you <i>where</i> and <i>how</i> the model changed, not whether it got better at your task. Pair this report with evaluation on real prompts.</p></section>
{''.join(secs)}
<section><h2>Glossary</h2><dl class="glossary">
<dt>Weight matrix (W)</dt><dd>A table of learned numbers inside a layer. Fine-tuning turns W into W + ΔW.</dd>
<dt>Attention (q/k/v/o_proj)</dt><dd>Decides which earlier tokens each token pays attention to, and what information flows between them.</dd>
<dt>MLP (gate/up/down_proj)</dt><dd>The per-token "thinking" block, where much factual and feature knowledge is believed to be stored.</dd>
<dt>Effective rank</dt><dd>How many independent directions a change uses. Low = targeted, high = broad.</dd>
<dt>Alignment</dt><dd>Whether the change pushes on patterns the original model already relied on.</dd>
<dt>Alpha</dt><dd>WeightWatcher's layer-quality score from the shape of the matrix's spectrum. Lower = more learned structure; 2–6 is healthy.</dd>
</dl><p class="note">Raw numbers: tensor_changes.csv in this folder.</p></section>
</body></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
