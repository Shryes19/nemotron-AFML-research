"""Arms F and G as players for the whole-episode test (wm/utility/episodes.py).

Each function returns predict_fn(state, actions) -> one predicted next observation per action,
made with the same prompt, model settings and answer length as the arm's branched-state predictions
(scripts/train_sft.py for F, rag_dropin/prepare_g_prompts.py + generate_predictions.py for G).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def f_predictor(adapter, config="configs/config.yaml", device="cuda"):
    """Arm F: the base model with a saved LoRA adapter (outputs/sft/<env>/budget_<n>/adapter)."""
    import torch
    import yaml
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from sft.model import generate, load_tokenizer, tokenize_prompt
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["sft"]
    max_len, max_new = int(cfg["max_seq_len"]), int(cfg["max_new_tokens"])
    tok = load_tokenizer(cfg["model_name"])
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, adapter).to(device).eval()

    def predict(state, actions):
        prompts = [tokenize_prompt(tok, state["obs"], a, max_len, max_new) for a in actions]
        return generate(model, tok, prompts, max_new, len(prompts), device)
    return predict


def g_predictor(rows, encoder=None, llm=None, encoder_device="cpu", workers=8):
    """Arm G: retrieve 5 rows of its training file, then ask the frozen Qwen on the LLM server.

    rows: G's training rows for one budget (g_buffers/<set>_b<n>.jsonl). NV-Embed and the 7B server do
    not fit on one 12 GB GPU together, so the encoder runs on the CPU unless encoder_device says otherwise.
    """
    for p in (str(ROOT), str(ROOT / "rag_dropin")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from rag_arm import HierarchicalRetriever, NVEmbedEncoder, VLLMQwen, prompt
    with open(rows, encoding="utf-8") as f:
        buffer = [json.loads(line) for line in f if line.strip()]
    encoder = encoder or NVEmbedEncoder(encoder_device)
    retriever = HierarchicalRetriever(buffer, encoder=encoder)
    llm = llm or VLLMQwen()
    failed = []

    def ask(text):
        try:
            return llm.predict(text)
        except RuntimeError as e:      # e.g. prompt too long: an empty prediction, as in generate_predictions.py
            failed.append(str(e)[:200])
            return ""

    def predict(state, actions):
        vecs = retriever.encode([state["obs"]] + list(actions))
        texts = [prompt(state["obs"], a, retriever.retrieve_vec(vecs[0], v)) for a, v in zip(actions, vecs[1:])]
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(ask, texts))
    predict.failed = failed
    return predict
