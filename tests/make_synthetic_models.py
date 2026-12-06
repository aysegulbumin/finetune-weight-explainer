"""Build a tiny Qwen3-shaped base model and a 'fine-tuned' copy with KNOWN edits:
  rank-2 edits in mlp.up_proj of layers 3-5, small noise in other MLPs, frozen attention, 5 token rows nudged.
Usage: python tests/make_synthetic_models.py [~/qwen3-0.6b]   then
       python compare_models.py --base base --finetuned finetuned
"""
import torch, shutil, sys, os
from transformers import Qwen3Config, AutoModelForCausalLM
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=192, num_hidden_layers=6,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
m = AutoModelForCausalLM.from_config(cfg)
# give base matrices some heavy-tailed structure so WW has something to fit
for n,p in m.named_parameters():
    if p.ndim==2 and "embed" not in n:
        U,S,V = torch.linalg.svd(p.data, full_matrices=False)
        S = S * (torch.arange(1,len(S)+1).float()**-0.6) * 5
        p.data = U@torch.diag(S)@V
m.save_pretrained("base")
# optional: pass a real Qwen3 folder to copy its tokenizer (lets the report decode token names)
if len(sys.argv) > 1:
    for f in ["tokenizer.json", "tokenizer_config.json"]:
        shutil.copy(os.path.join(os.path.expanduser(sys.argv[1]), f), "base/")
# fine-tuned: low-rank edits in MLP up_proj of layers 3-5, freeze attention, bump a few token rows
g = torch.Generator().manual_seed(1)
for n,p in m.named_parameters():
    if "mlp.up_proj" in n and any(f"layers.{i}." in n for i in (3,4,5)):
        A = torch.randn(p.shape[0],2,generator=g); B = torch.randn(2,p.shape[1],generator=g)
        p.data += 0.05*A@B
    elif "mlp" in n and p.ndim==2:
        p.data += 0.002*torch.randn(p.shape,generator=g)
emb = m.model.embed_tokens.weight.data
for tid in [9707, 1879, 21806, 74, 3555]:   # some arbitrary tokens
    emb[tid] += 0.5*torch.randn(emb.shape[1],generator=g)
m.save_pretrained("finetuned")
print("ok")
