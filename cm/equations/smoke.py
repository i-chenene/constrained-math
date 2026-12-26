"""Exercise the actual trainers and reload each adapter on CPU, without downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

from cm.common import read
from .compare import STAGES, compare
from .evaluate import evaluate
from .model import load, predictor
from .train import encode, train


# Each equation is one token. A random policy can sample a mix of correct,
# incorrect and malformed completions, so this exercises real GRPO gradients.
EQUATIONS = ["x+1=19", "x+2=20", "2*x=36", "x=18", "x+2=21"]


def tiny_model(path):
    alphabet = ["<pad>", "<eos>", "<unk>", *EQUATIONS]
    backend = Tokenizer(models.WordLevel({c: i for i, c in enumerate(alphabet)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>", pad_token="<pad>",
        model_max_length=1024, bos_token="<unk>",
        chat_template="{{messages[0]['content']}}")
    tok.save_pretrained(path)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=1024, eos_token_id=1, pad_token_id=0,
                         bos_token_id=2, tie_word_embeddings=True)
    Qwen2ForCausalLM(config).save_pretrained(path)
    return tok


def main():
    set_seed(42)
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        source = str(Path(tmp) / "tiny")
        tok = tiny_model(source)
        rows = [dict(question="Quel nombre augmenté de 1 donne 19 ?",
                     equation=EQUATIONS[0], answer=18, split="train", group="1"),
                dict(question="Quel nombre augmenté de 2 donne 20 ?",
                     equations=[EQUATIONS[1]], answer="x=18", domain={"x": "real"},
                     variables={"x": "nombre cherché"}, split="train", group="2")]
        example = encode(tok, rows[0])
        assert example["labels"][0] == -100 and example["labels"][-2:] == [3, tok.eos_token_id]
        data = Path(tmp) / "smoke.jsonl"
        data.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        for stage in STAGES[1:]:
            folder = train(stage, tmp, steps=2, data=data, source=source, cpu=True)
            model, _ = load(folder, cpu=True)
            run = read(folder / "run.json")
            assert run["steps"] == 2
            weights = load_file(folder / "adapter_model.safetensors")
            assert any(row.get("grad_norm", 0) > 0 for row in run["history"])
            model.eval()
            tokens = torch.tensor([[2, 3]])
            if stage == "sft":
                reference = model(tokens).logits.detach()
            else:
                with model.disable_adapter():
                    torch.testing.assert_close(model(tokens).logits, reference)
                assert not torch.equal(model(tokens).logits, reference)
                log = read(folder / "rollouts.json")
                assert len(log) == 2
                assert any(row["varying_groups"] > 0 for row in log)
                assert any(w.count_nonzero() for k, w in weights.items() if "lora_B" in k)
                assert bool(log[0]["post_rates"]) == (stage == "adaptive")
                assert log[1]["weights"] == log[0]["next_weights"]
                assert any(log[0]["weights"].values()) == (stage != "grpo")
                assert (log[1]["weights"] != log[0]["weights"]) == (stage == "adaptive")
            print(f"{stage} OK")

        validation = [dict(question="Je triple un nombre et trouve 54. Quel est ce nombre ?",
                           equation="3*x=54", answer="x=18", family="test", domain={"x": "real"})]
        reports = {}
        for stage in STAGES:
            path = None if stage == "base" else Path(tmp) / "42" / stage
            result = evaluate(validation, predictor(path, source=source, cpu=True))
            reports[stage] = dict(result, stage=stage, corpus="smoke", split="validation")
        assert compare(reports)["n"] == 1
        print("Five-policy evaluation OK")


if __name__ == "__main__":
    main()
