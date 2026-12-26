"""Exercise the actual trainers and reload each adapter on CPU, without downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

from cm.common import read
from .data import dataset
from .model import load
from .train import encode, train


def tiny_model(path):
    alphabet = ["<pad>", "<eos>", "<unk>", *"0123456789x=+-*/()"]
    backend = Tokenizer(models.WordLevel({c: i for i, c in enumerate(alphabet)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>", pad_token="<pad>",
        chat_template="{{messages[0]['content']}}")
    tok.save_pretrained(path)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=1024, eos_token_id=1, pad_token_id=0,
                         bos_token_id=2, tie_word_embeddings=True)
    Qwen2ForCausalLM(config).save_pretrained(path)
    example = encode(tok, dataset()["train"][0])
    assert example["labels"][0] == -100 and example["labels"][-1] == tok.eos_token_id


def main():
    set_seed(42)
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        source = str(Path(tmp) / "tiny")
        tiny_model(source)
        data = Path(tmp) / "smoke.jsonl"
        data.write_text("\n".join(json.dumps(dict(row, split="train", group=str(i)))
                                  for i, row in enumerate(dataset()["train"][:16])), encoding="utf8")
        for stage in ("sft", "grpo", "adaptive"):
            folder = train(stage, tmp, steps=2, data=data, source=source, cpu=True)
            model, _ = load(folder, cpu=True)
            assert model.peft_config and read(folder / "run.json")["steps"] == 2
            if stage != "sft":
                log = read(folder / "rollouts.json")
                assert len(log) == 2
                assert any(log[1]["weights"].values()) == (stage == "adaptive")
            print(f"{stage} OK")


if __name__ == "__main__":
    main()
