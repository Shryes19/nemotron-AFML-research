"""LLM-JEPA option of the SFT trainer (arm D3) on a tiny random causal LM, CPU only."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("peft")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from sft.model import _microbatch_loss, embed_stats, train_lora  # noqa: E402


def tiny_lm():
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                     num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=4, max_position_embeddings=128))
    return get_peft_model(m, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                        task_type="CAUSAL_LM"))


def ex(prompt, answer):
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer,
            "cut": False, "view_b": answer}


CHUNK = [ex([1, 2, 3, 4, 5], [10, 11, 2]), ex([6, 7, 8], [12, 13, 14, 2])]
N_TOK = 7


def test_lambda_zero_is_plain_sft():
    m = tiny_lm()
    loss, jl = _microbatch_loss(m, CHUNK, N_TOK, "cpu", {"jepa_lambda": 0.0}, 2)
    assert jl is None and torch.isfinite(loss)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_jepa_term_adds_loss_and_gradients(k):
    m = tiny_lm()
    base, _ = _microbatch_loss(m, CHUNK, N_TOK, "cpu", {"jepa_lambda": 0.0}, 2)
    m.zero_grad()
    cfg = {"jepa_lambda": 1.0, "jepa_k": k, "_pred_token_id": 63}
    loss, jl = _microbatch_loss(m, CHUNK, N_TOK, "cpu", cfg, 2)
    assert jl is not None and 0.0 <= float(jl) <= 2.0
    assert float(loss) == pytest.approx(float(base) + float(jl), rel=1e-4)
    grads = [p.grad for n, p in m.named_parameters() if "lora" in n and p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_k0_uses_last_prompt_token():
    """k = 0 prediction = hidden state at the last prompt token of each row (left padding)."""
    m = tiny_lm().eval()
    from sft.model import _last_hidden, jepa_term
    with torch.no_grad():
        direct = _last_hidden(m, [e["input_ids"][:-len(e["view_b"])] for e in CHUNK], "cpu")
        target = _last_hidden(m, [e["view_b"] for e in CHUNK], "cpu")
        want = (1 - torch.nn.functional.cosine_similarity(direct, target, dim=-1)).mean()
        got = jepa_term(m, CHUNK, {"jepa_k": 1, "_pred_token_id": 63}, "cpu")
    assert float(want) != pytest.approx(float(got))      # k=1 appends a [PRED] token
    loss, jl = _microbatch_loss(m, CHUNK, N_TOK, "cpu", {"jepa_lambda": 1.0, "jepa_k": 0}, 2)
    assert float(jl) == pytest.approx(float(want), abs=1e-5)


def test_train_loop_logs_jepa():
    m = tiny_lm()
    hist = train_lora(m, CHUNK * 4, 3, {"batch_size": 4, "micro_batch": 2, "jepa_lambda": 0.5,
                                        "jepa_k": 1, "_pred_token_id": 63, "lr": 1e-3},
                      "cpu", log_every=100)
    assert len(hist["jepa"]) == 3 and len(hist["loss"]) == 3


@pytest.mark.parametrize("k", [0, 1])
def test_embed_stats_collapse_check(k):
    m = tiny_lm()
    exs = CHUNK + [ex([9, 3, 5], [20, 21, 2]), ex([4, 4, 1, 7], [30, 2])]
    r = embed_stats(m, exs, {"jepa_k": k, "_pred_token_id": 63}, "cpu", mb=3)
    assert 1.0 <= r["erank_target"] <= len(exs) and 1.0 <= r["erank_pred"] <= len(exs)
    assert -1.0 <= r["target_pair_cos"] <= 1.0 and -1.0 <= r["pred_target_cos"] <= 1.0
    assert m.training   # restored


def test_infonce_loss_runs_and_masks_identical_targets():
    m = tiny_lm()
    cfg = {"jepa_lambda": 1.0, "jepa_k": 1, "_pred_token_id": 63, "jepa_loss": "infonce",
           "jepa_bank": 4}
    dup = CHUNK + [ex([9, 3, 5], [10, 11, 2])]        # same next obs as row 0
    loss, jl = _microbatch_loss(m, dup, 10, "cpu", cfg, 3)
    assert jl is not None and torch.isfinite(jl) and torch.isfinite(loss)
    assert len(cfg["_jepa_bank"]) == 3
    _microbatch_loss(m, CHUNK, N_TOK, "cpu", cfg, 2)
    assert len(cfg["_jepa_bank"]) == 4                 # capped at jepa_bank


def test_infonce_training_clears_bank():
    m = tiny_lm()
    cfg = {"jepa_lambda": 1.0, "jepa_k": 0, "jepa_loss": "infonce", "batch_size": 2,
           "micro_batch": 1, "lr": 1e-3}
    hist = train_lora(m, CHUNK * 2, 3, cfg, "cpu")
    assert "_jepa_bank" not in cfg and len(hist["jepa"]) == 3


def test_middle_layer_option():
    m = tiny_lm()
    cfg = {"jepa_lambda": 1.0, "jepa_k": 1, "_pred_token_id": 63, "jepa_layer": -2}
    loss, jl = _microbatch_loss(m, CHUNK, N_TOK, "cpu", cfg, 2)
    assert torch.isfinite(jl)
    r = embed_stats(m, CHUNK, cfg, "cpu")
    assert r["erank_target"] >= 1.0
