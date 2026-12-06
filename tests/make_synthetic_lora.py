"""Build a rank-4 LoRA adapter (q_proj, v_proj) on the synthetic base. Needs: pip install peft
Usage: python tests/make_synthetic_lora.py && python compare_models.py --base base --finetuned lora_adapter
"""
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
torch.manual_seed(2)
m = AutoModelForCausalLM.from_pretrained("base")
p = get_peft_model(m, LoraConfig(r=4, target_modules=["q_proj","v_proj"], lora_alpha=8))
for n,w in p.named_parameters():
    if "lora_B" in n: w.data.normal_(0,0.05)
p.save_pretrained("lora_adapter")
