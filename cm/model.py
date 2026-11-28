import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from .common import CFG, OUT


def load():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires a CUDA GPU with BF16 support.")
    local = OUT / "model" / CFG["revision"]
    source = str(local) if (local / "model.safetensors").exists() else CFG["model"]
    kwargs = {"revision": CFG["revision"]}
    tok = AutoTokenizer.from_pretrained(source, padding_side="left", **kwargs)
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", **kwargs).cuda()
    # Clear checkpoint sampling defaults before Transformers merges generation settings.
    model.generation_config = GenerationConfig(**decoding(tok))
    return model, tok


def lora():
    return LoraConfig(r=CFG["rank"], lora_alpha=CFG["alpha"], lora_dropout=0.0,
                      target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")


def chat(text):
    return [{"role": "user", "content": text}]


def decoding(tok):
    return dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                repetition_penalty=1.0, eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id)

