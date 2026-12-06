"""End-to-end test: plant known edits in a tiny Qwen3 model and check the report recovers them.

Run:  pip install -e ".[test]"  &&  pytest -q
"""
import pandas as pd
import pytest
import torch

from finetune_explainer import compare_models


def _tiny_qwen3():
    from transformers import Qwen3Config, AutoModelForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=1000, hidden_size=64, intermediate_size=192, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    return AutoModelForCausalLM.from_config(cfg)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    m = _tiny_qwen3()
    m.save_pretrained(root / "base")
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layers.2.mlp.up_proj" in n:                       # planted rank-2 edit
                p += 0.5 * torch.randn(p.shape[0], 2, generator=g) @ torch.randn(2, p.shape[1], generator=g)
        m.model.embed_tokens.weight[[11, 22, 33]] += 1.0           # planted token edits
    m.save_pretrained(root / "finetuned")
    return root


def test_full_finetune(models):
    report = compare_models(models / "base", models / "finetuned", out=models / "out", weightwatcher=False)
    assert report.exists()
    df = pd.read_csv(models / "out" / "tensor_changes.csv")
    changed = df[df.norm_delta > 0]
    names = set(changed.name)
    assert "model.layers.2.mlp.up_proj.weight" in names
    assert "model.embed_tokens.weight" in names
    assert len(names) == 2, f"only planted tensors should change, got {names}"
    up = changed[changed.module == "up_proj"].iloc[0]
    assert round(up.eff_rank) == 2 and up.energy_top8 > 0.99
    html = report.read_text()
    assert "Targeted hotspots" in html and "L2.up_proj" in html


def test_lora_adapter(models):
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(str(models / "base"))
    pm = peft.get_peft_model(base, peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], lora_alpha=8))
    with torch.no_grad():
        for n, w in pm.named_parameters():
            if "lora_B" in n:
                w.normal_(0, 0.05)
    pm.save_pretrained(str(models / "lora"))
    compare_models(models / "base", models / "lora", out=models / "out_lora", weightwatcher=False)
    df = pd.read_csv(models / "out_lora" / "tensor_changes.csv")
    changed = df[df.norm_delta > 0]
    assert set(changed.module) == {"q_proj", "v_proj"}
    assert changed.eff_rank.max() <= 4.5
