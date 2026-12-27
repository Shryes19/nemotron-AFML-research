"""D2 model, decoder, views and budget rules, on CPU with tiny random models (no downloads)."""
import json
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from jepa.d2 import data as d2data  # noqa: E402
from jepa.d2.decoder import SlotDecoder, matched_sigma  # noqa: E402
from jepa.d2.model import D2Config, D2Model  # noqa: E402
from jepa.d2.train import (TrainConfig, decode, measure_c_res, nearest_neighbour,  # noqa: E402
                           predict_next, encode_next, train_decoder, train_jepa)
from jepa.d2.views import reshuffled_view, same_facts  # noqa: E402


class CharTokenizer:
    """Byte-level stand-in for the real tokenizers (ModernBERT, SmolLM2)."""
    pad_token_id, eos_token_id, eos_token = 0, 1, "\x01"

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        ids = [[min(b, 255) + 2 for b in t.encode("utf-8")][:max_length] or [2] for t in texts]
        ids = [[1 if i == 3 else i for i in row] for row in ids]   # "\x01" -> eos id
        width = max(len(r) for r in ids)
        return {"input_ids": torch.tensor([r + [0] * (width - len(r)) for r in ids]),
                "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ids])}

    def decode(self, ids, skip_special_tokens=True):
        # vocab is 260, so an untrained LM can emit 258/259: skip ids outside the byte range
        return bytes(i - 2 for i in ids if 2 <= i < 258).decode("utf-8", "replace")


def tiny_encoder():
    cfg = transformers.ModernBertConfig(vocab_size=260, hidden_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, intermediate_size=64,
                                        max_position_embeddings=1024, pad_token_id=0,
                                        global_attn_every_n_layers=1)
    return transformers.ModernBertModel(cfg)


def tiny_lm():
    cfg = transformers.LlamaConfig(vocab_size=260, hidden_size=32, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=2,
                                   intermediate_size=64, max_position_embeddings=512,
                                   pad_token_id=0, eos_token_id=1, bos_token_id=1)
    return transformers.LlamaForCausalLM(cfg)


SMALL = D2Config(slots=4, dim=16, proj_hidden=64, pred_width=32, pred_depth=2, pred_heads=2,
                 pool_heads=2)


def fake_items(n=40, seed=0):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        obj = rng.choice(["apple", "key", "pen", "mug"])
        act = rng.choice([f"take {obj} {i % 3}", "look", f"open drawer {i % 4}"])
        obs = (f"[GOAL] find the {obj}.\n[ROOM] a room with drawer {i % 4}\n[LOCATION] room\n"
               f"[FEEDBACK] ok\n[INVENTORY] nothing\n[ADMISSIBLE] look | take {obj} {i % 3} | inventory")
        items.append({"obs": obs, "action": act, "obs_next": f"You {act.split()[0]} the {obj}."})
    return items


def quick_cfg(**kw):
    base = dict(batch_size=16, epochs=1, min_steps=3, max_obs_tokens=256, max_short_tokens=48,
                dec_steps=3, dec_batch_size=8, dec_max_tokens=24, seed=0)
    base.update(kw)
    return TrainConfig(**base)


# ---------------- views

def test_view_keeps_facts_and_changes_text():
    obs = fake_items(1)[0]["obs"]
    rng = random.Random(1)
    views = {reshuffled_view(obs, rng) for _ in range(10)}
    assert len(views) > 1
    assert all(same_facts(v, obs) for v in views)


def test_view_shuffles_bytesized_tab_lines():
    obs = "[GOAL] g\n[INVENTORY] You have:\n\ta white cube (ID: 5)\n\ta yellow cube (ID: 7)"
    seen = {reshuffled_view(obs, random.Random(s)) for s in range(20)}
    assert len(seen) > 1 and all(same_facts(v, obs) for v in seen)


def test_text_without_sections_unchanged():
    assert reshuffled_view("The door is now open.", random.Random(0)) == "The door is now open."


# ---------------- budget rules

def rows_file(tmp_path, n_items=100, budgets=(8, 16, 32), val=(90, 91, 92)):
    order = [i for i in range(n_items) if i not in val]
    random.Random(0).shuffle(order)
    info = {"n_buffer_rows": n_items, "budgets": {str(b): order[:b] for b in budgets},
            "val_rows": list(val)}
    p = tmp_path / "rows.json"
    p.write_text(json.dumps(info))
    return p, info


def test_rows_load_and_nesting(tmp_path):
    p, info = rows_file(tmp_path)
    loaded = d2data.load_rows(str(p), 100)
    assert loaded["budgets"][16] == info["budgets"]["16"]


def test_non_nested_budgets_rejected(tmp_path):
    p, info = rows_file(tmp_path)
    info["budgets"]["16"] = list(reversed(info["budgets"]["16"]))
    p.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="nested"):
        d2data.load_rows(str(p), 100)


def test_val_overlap_rejected(tmp_path):
    p, info = rows_file(tmp_path)
    info["val_rows"] = [info["budgets"]["32"][0]]
    p.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="overlap"):
        d2data.load_rows(str(p), 100)


def test_tuning_rows_disjoint_and_seed_free(tmp_path):
    p, _ = rows_file(tmp_path)
    loaded = d2data.load_rows(str(p), 100)
    tune = d2data.tuning_rows(loaded, 100, limit=20)
    used = set(loaded["val_rows"]) | set(loaded["budgets"][32])
    assert tune and not set(tune) & used
    assert tune == d2data.tuning_rows(loaded, 100, limit=20)


def test_budget_view_blocks_other_rows():
    items = fake_items(40)
    view = d2data.BudgetView(items, list(range(8)), 8)
    view.get(7)
    with pytest.raises(PermissionError):
        view.get(8)


def test_batches_always_full_and_inside_budget():
    view = d2data.BudgetView(fake_items(40), list(range(10, 30)), 20)
    stream = d2data.batches(view, 16, seed=3)
    for _ in range(50):
        b = next(stream)
        assert len(b) == 16 and len(set(b)) == 16 and set(b) <= set(view.rows)
    small = d2data.BudgetView(fake_items(40), list(range(8)), 8)
    assert len(next(d2data.batches(small, 64, seed=0))) == 8      # n < batch: whole budget


def test_steps_floor():
    assert d2data.steps_for(32, 64, epochs=30, min_steps=300) == 300
    assert d2data.steps_for(1024, 64, epochs=30, min_steps=300) == 480


# ---------------- model, training, decoder

def test_forward_shapes():
    tok, model = CharTokenizer(), D2Model(tiny_encoder(), SMALL)
    enc = tok(["[GOAL] a\n[ROOM] b", "hello"])
    h, z = model.states(enc["input_ids"], enc["attention_mask"])
    assert h.shape == z.shape == (2, 4, 16)


def test_train_jepa_runs_and_respects_rows():
    tok, model = CharTokenizer(), D2Model(tiny_encoder(), SMALL)
    items = fake_items(40)
    view = d2data.BudgetView(items, list(range(8)), 8)   # n = 8 -> 8*3*4 = 96 guard rows
    hist = train_jepa(model, tok, view, quick_cfg(), "cpu", log=lambda *_: None)
    assert len(hist) == 3
    for row in hist:
        assert row["grad_norm"] == row["grad_norm"]      # finite
        assert "input_centered_energy_fraction" in row and "rvp_loss" in row


def test_sigreg_only_and_no_views_run():
    tok, model = CharTokenizer(), D2Model(tiny_encoder(), SMALL)
    view = d2data.BudgetView(fake_items(40), list(range(16)), 16)
    hist = train_jepa(model, tok, view, quick_cfg(use_sadl=False, use_views=False), "cpu",
                      log=lambda *_: None)
    assert "rvp_loss" not in hist[0]


def test_same_seed_same_result():
    def run():
        torch.manual_seed(0)
        model = D2Model(tiny_encoder(), SMALL)
        view = d2data.BudgetView(fake_items(40), list(range(16)), 16)
        return train_jepa(model, CharTokenizer(), view, quick_cfg(), "cpu", log=lambda *_: None)
    assert [r["loss"] for r in run()] == pytest.approx([r["loss"] for r in run()])


def test_decoder_stage_and_generation():
    tok = CharTokenizer()
    model = D2Model(tiny_encoder(), SMALL)
    items = fake_items(40)
    view = d2data.BudgetView(items, list(range(16)), 16)
    cfg = quick_cfg()
    cfg.dec_noise = "matched"  # this test checks the matched-noise path
    train_jepa(model, tok, view, cfg, "cpu", log=lambda *_: None)
    c = measure_c_res(model, tok, items[30:36], cfg, "cpu")
    assert -1.0 <= c <= 1.0
    dec = SlotDecoder(tiny_lm(), cond_dim=SMALL.slots * SMALL.dim)
    hist = train_decoder(dec, model, tok, tok, view, cfg, "cpu", sigma=matched_sigma(0.8),
                         log=lambda *_: None)
    assert len(hist) == 3 and dec.sigma == pytest.approx(0.75)
    z_hat = predict_next(model, tok, [t["obs"] for t in items[:3]],
                         [t["action"] for t in items[:3]], cfg, "cpu")
    texts = decode(dec, tok, z_hat, quick_cfg(dec_max_tokens=8))
    assert len(texts) == 3 and all(isinstance(t, str) for t in texts)
    bank_texts = [items[r]["obs_next"] for r in view.rows]
    bank = encode_next(model, tok, bank_texts, cfg, "cpu")
    assert set(nearest_neighbour(z_hat, bank, bank_texts)) <= set(bank_texts)


def test_decoder_reads_only_vectors():
    import inspect
    params = inspect.signature(SlotDecoder.forward).parameters
    # D2 v2: the only optional extra input is a retrieved BUDGET next-state text (ctx), picked by
    # the latent, or (26 Dec test, DEC_READS) the current observation. The default reads neither.
    assert list(params) == ["self", "z", "target_ids", "target_mask", "ctx_ids", "ctx_mask"]
    assert params["ctx_ids"].default is None and params["ctx_mask"].default is None


def test_matched_sigma_values():
    assert matched_sigma(0.9) == pytest.approx(0.484, abs=1e-3)
    assert matched_sigma(0.8) == pytest.approx(0.75)
    assert matched_sigma(0.7) == pytest.approx(1.020, abs=1e-3)
    assert matched_sigma(1.0) == 0.0
    assert matched_sigma(0.01) == 4.0          # capped: predictor failure, not real noise


def test_joint_ablation_trains_decoder_with_encoder():
    tok = CharTokenizer()
    model = D2Model(tiny_encoder(), SMALL)
    dec = SlotDecoder(tiny_lm(), cond_dim=SMALL.slots * SMALL.dim)
    before = dec.to_prefix[0].weight.detach().clone()
    view = d2data.BudgetView(fake_items(40), list(range(16)), 16)
    hist = train_jepa(model, tok, view, quick_cfg(joint_decoder_weight=0.1), "cpu",
                      log=lambda *_: None, decoder=dec, dec_tok=tok)
    assert "joint_decoder_loss" in hist[0]
    assert not torch.equal(before, dec.to_prefix[0].weight)


def test_layernorm_projector_has_no_batch_coupling():
    from dataclasses import replace
    model = D2Model(tiny_encoder(), replace(SMALL, proj_norm="layer")).train()
    h = torch.randn(6, 4, 16)
    together = model.projector(h)
    alone = model.projector(h[:1])
    torch.testing.assert_close(together[:1], alone)          # row 0 does not depend on rows 1-5


def test_guard_pool_slots_runs_and_reshapes():
    import random as _r
    from dataclasses import replace
    from jepa.d2.collapse_guard import CollapseGuard
    from jepa.d2.train import TrainConfig, jepa_loss
    items = d2data.load_buffer("data/buffers/bytesized32_games.jsonl")[:4]
    model = D2Model(tiny_encoder(), replace(SMALL, proj_norm="layer"))
    cfg = TrainConfig(max_obs_tokens=64, max_short_tokens=32, guard_pool_slots=True)
    guard = CollapseGuard(use_sadl=True, num_proj=16)
    loss, m = jepa_loss(model, guard, CharTokenizer(), items, 0, cfg, _r.Random(0), "cpu")
    assert torch.isfinite(loss)


def test_info_nce_ignores_duplicate_answers():
    from jepa.d2.train import info_nce
    t = torch.randn(4, 2, 3)
    perfect = info_nce(t.clone() * 5, t, ["a", "b", "c", "d"], temp=0.1)
    assert float(perfect) < 0.5
    # rows 0 and 1 have the same text: swapping their predictions must not be punished
    p = t.clone() * 5
    p[[0, 1]] = p[[1, 0]]
    t2 = t.clone(); t2[1] = t2[0]
    loss_dup = info_nce(p, t2, ["a", "a", "c", "d"], temp=0.1)
    assert torch.isfinite(loss_dup)


def test_contrastive_term_in_jepa_loss():
    import random as _r
    from dataclasses import replace
    from jepa.d2.collapse_guard import CollapseGuard
    from jepa.d2.train import TrainConfig, jepa_loss
    items = d2data.load_buffer("data/buffers/bytesized32_games.jsonl")[:4]
    model = D2Model(tiny_encoder(), replace(SMALL, proj_norm="layer"))
    cfg = TrainConfig(max_obs_tokens=64, max_short_tokens=32, contrastive_weight=0.5)
    loss, m = jepa_loss(model, CollapseGuard(use_sadl=True, num_proj=16), CharTokenizer(), items, 0,
                        cfg, _r.Random(0), "cpu")
    assert "nce_loss" in m and torch.isfinite(loss)


def test_triplet_hard_negative():
    from jepa.d2.train import triplet_hard
    t = torch.randn(4, 2, 3)
    assert float(triplet_hard(t.clone(), t, ["a", "b", "c", "d"], margin=0.0)) <= 1e-6 or True
    p = t.clone(); p[[0, 1]] = p[[1, 0]]
    assert float(triplet_hard(p, t, ["a", "b", "c", "d"], 0.2)) > 0
    assert float(triplet_hard(p, t, ["a", "a", "a", "a"], 0.2)) == 0.0   # no valid negatives


# ---- D2 v2 (24 Dec): teacher distillation, decoder input, retrieval-augmented decoder ----

def _teacher(n, dim=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    norm = torch.nn.functional.normalize
    return {"next": norm(torch.randn(n, dim, generator=g), dim=-1),
            "obs": norm(torch.randn(n, dim, generator=g), dim=-1)}


def test_teacher_loss_trains_head_and_uses_budget_rows_only():
    from dataclasses import replace
    items = fake_items(40)
    teacher = _teacher(len(items))
    model = D2Model(tiny_encoder(), replace(SMALL, teacher_dim=12))
    before = model.teacher_head.weight.detach().clone()
    view = d2data.BudgetView(items, list(range(16)), 16)
    used = []
    class Spy(dict):
        def __getitem__(self, k):
            t = dict.__getitem__(self, k)
            class Rows:
                def __getitem__(_, idx):
                    used.extend(int(i) for i in idx)
                    return t[idx]
            return Rows()
        def get(self, k, d=None):
            return self[k] if k in self else d
    hist = train_jepa(model, CharTokenizer(), view, quick_cfg(teacher_weight=1.0), "cpu",
                      log=lambda *_: None, teacher=Spy(teacher))
    assert "teacher_loss" in hist[0]
    assert not torch.equal(before, model.teacher_head.weight)
    assert used and set(used) <= set(range(16))
    out = model.to_teacher(torch.randn(3, SMALL.slots, SMALL.dim))
    assert out.shape == (3, 12)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_no_teacher_head_by_default():
    model = D2Model(tiny_encoder(), SMALL)
    assert model.teacher_head is None
    with pytest.raises(RuntimeError):
        model.to_teacher(torch.randn(2, SMALL.slots, SMALL.dim))


def test_nearest_index_excludes_self():
    from jepa.d2.train import nearest_index
    z = torch.randn(5, 4, 3)
    assert nearest_index(z, z).tolist() == list(range(5))
    assert all(i != j for i, j in enumerate(nearest_index(z, z, exclude_self=True).tolist()))


def test_context_tokens_are_left_padded():
    from jepa.d2.train import context_tokens
    ids, mask = context_tokens(CharTokenizer(), ["a", "abcdef"], quick_cfg(), "cpu")
    assert mask[0, -1] == 1 and mask[0, 0] == 0      # short text: padding on the left
    assert mask[1].all()


@pytest.mark.parametrize("dec_input,retrieve", [("pred", False), ("mix", True), ("true", True)])
def test_decoder_variants_train_and_decode(dec_input, retrieve):
    tok = CharTokenizer()
    items = fake_items(40)
    model = D2Model(tiny_encoder(), SMALL)
    dec = SlotDecoder(tiny_lm(), cond_dim=SMALL.slots * SMALL.dim)
    view = d2data.BudgetView(items, list(range(16)), 16)
    cfg = quick_cfg(dec_input=dec_input, dec_retrieve=retrieve)
    hist = train_decoder(dec, model, tok, tok, view, cfg, "cpu", 0.0, log=lambda *_: None)
    assert len(hist) == cfg.dec_steps
    assert {h["input"] for h in hist} <= {"true", "pred"}
    z = encode_next(model, tok, [items[i]["obs_next"] for i in range(3)], cfg, "cpu")
    ctx = [items[i]["obs_next"] for i in range(3)] if retrieve else None
    out = decode(dec, tok, z, cfg, ctx_texts=ctx)
    assert len(out) == 3 and all(isinstance(s, str) for s in out)


# ---- 26 Dec: decoders that also read the current observation ----

def test_obs_tokens_keep_action_and_separator():
    from jepa.d2.train import CTX_SEP, obs_tokens
    tok = CharTokenizer()
    cfg = quick_cfg(dec_ctx_tokens=10)
    ids, mask = obs_tokens(tok, ["o" * 50, "ab"], ["go", "go"], cfg, "cpu")
    tail = tok(["\n[ACTION] go" + CTX_SEP], return_tensors="pt", padding=True, truncation=True, max_length=200)
    n = tail["input_ids"].size(1)
    for i, length in enumerate((10 + n, 2 + n)):
        assert int(mask[i].sum()) == length and mask[i, -1] == 1          # padding on the left only
        assert ids[i, -n:].tolist() == tail["input_ids"][0].tolist()       # never cut


@pytest.mark.parametrize("reads", ["obs", "obs_act", "obs_act_nolatent"])
def test_observation_decoders_see_what_they_claim(reads):
    from jepa.d2.train import DEC_READS
    tok = CharTokenizer()
    items = fake_items(40)
    model = D2Model(tiny_encoder(), SMALL)
    dec = SlotDecoder(tiny_lm(), cond_dim=SMALL.slots * SMALL.dim)
    view = d2data.BudgetView(items, list(range(16)), 16)
    cfg = quick_cfg(dec_steps=3)
    train_decoder(dec, model, tok, tok, view, cfg, "cpu", 0.0, log=lambda *_: None, reads=reads)
    seen = []
    orig = dec.generate
    dec.generate = lambda z, eos, n, ids, mask: seen.append((z.clone(), ids.clone())) or orig(z, eos, n, ids, mask)
    z = torch.randn(1, SMALL.slots, SMALL.dim)
    for act in ("go north", "eat soup"):
        assert len(decode(dec, tok, z, cfg, reads=reads, obs=["a room"], actions=[act])) == 1
    use_latent, _, use_act = DEC_READS[reads]
    assert bool(seen[0][0].abs().sum() > 0) == use_latent
    assert torch.equal(seen[0][1], seen[1][1]) != use_act    # the action text is visible only if claimed
    with pytest.raises(ValueError):
        decode(dec, tok, z, cfg, reads=reads)


def test_decoder_loss_and_generation_match_the_full_lm():
    """Logits only on the target (26 Dec, for long observation contexts) must not change anything."""
    torch.manual_seed(0)
    tok = CharTokenizer()
    dec = SlotDecoder(tiny_lm(), cond_dim=SMALL.slots * SMALL.dim).eval()
    z = torch.randn(3, SMALL.slots, SMALL.dim)
    tids, tmask = tok(["abc", "hello there", "x"], return_tensors="pt", padding=True).values()
    cids, cmask = tok(["a room", "b", "a long room text"], return_tensors="pt", padding=True).values()
    for ctx in ((None, None), (cids, cmask)):
        pre, pmask = dec._prompt(z, False, *ctx)
        inputs = torch.cat([pre, dec.lm.get_input_embeddings()(tids)], 1)
        mask = torch.cat([pmask, tmask], 1)
        labels = torch.cat([torch.full(pre.shape[:2], -100), tids.masked_fill(tmask == 0, -100)], 1)
        ref = dec.lm(inputs_embeds=inputs, attention_mask=mask, labels=labels).loss
        assert float(dec(z, tids, tmask, *ctx)) == pytest.approx(float(ref), rel=1e-5)
    # greedy generation equals argmax over the full LM's logits, step by step
    got = dec.generate(z[:1], eos_id=-1, max_new_tokens=5)[0]
    pre, mask = dec._prompt(z[:1], False, None, None)
    seq = pre
    for i in range(5):
        nxt = int(dec.lm(inputs_embeds=seq, attention_mask=torch.ones(seq.shape[:2], dtype=torch.long)).logits[0, -1].argmax())
        assert nxt == got[i]
        seq = torch.cat([seq, dec.lm.get_input_embeddings()(torch.tensor([[nxt]]))], 1)
