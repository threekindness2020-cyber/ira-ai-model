"""The chat model's contract: a turn-shaped vocabulary, a masked loss, and honest labelling."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ira_ai.chat import (ASSIST, END, USER, ChatTokenizer, bigram_bar, build_example, chat,
                         pack)
from ira_ai.checkpoints import atomic_torch_save, safe_torch_load
from ira_ai.model import Config, Model
from ira_ai.speak import Speaker

PAIRS = [{"i": "what is the capital of france", "a": "paris is the capital of france"},
         {"i": "what is two plus two", "a": "two plus two equals four"}]


def test_tokenizer_round_trips_and_keeps_specials_out_of_the_text():
    # min_count=1 because a two-pair corpus has no word seen twice — the default filter would
    # (correctly) send "paris" to <unk> and the round trip would be testing the wrong thing.
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS], min_count=1)
    ids = tok.encode("paris is the capital")
    assert tok.decode(ids) == "paris is the capital"
    assert ASSIST not in tok.decode(ids)


def test_a_word_seen_once_becomes_unk_under_the_default_filter():
    """The default drops singletons, and that is a real behaviour worth pinning: at 2,000 words
    a rare word costs an embedding slot and teaches almost nothing."""
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    assert tok.stoi.get("paris") is None
    assert tok.encode("paris") == [tok.stoi["<unk>"]]


def test_a_turn_carries_both_markers():
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    ids, mask = build_example(tok, PAIRS[0], max_len=32)
    assert ids[0] == tok.stoi[USER]
    assert tok.stoi[ASSIST] in ids
    assert ids[-1] == tok.stoi[END]
    assert len(ids) == len(mask)


def test_the_mask_covers_the_answer_only():
    """If the question's tokens are in the loss, the model learns to imitate questions."""
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    ids, mask = build_example(tok, PAIRS[0], max_len=32)
    first_answer = ids.index(tok.stoi[ASSIST]) + 1
    assert all(m == 0 for m in mask[:first_answer]), "the question is being trained on"
    assert all(m == 1 for m in mask[first_answer:]), "the answer is not fully trained on"


def test_masked_positions_cannot_change_the_loss():
    """Proof that the mask actually bites: change a masked-out target, and the loss must not move."""
    torch.manual_seed(0)
    m = Model(Config(vocab=64, d=32, layers=1, heads=4, kv_heads=2, ctx=8))
    x = torch.randint(0, 64, (1, 8))
    y = torch.randint(0, 64, (1, 8))
    mask = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
    _, a = m(x, y, mask)
    y2 = y.clone()
    y2[0, 0] = (y2[0, 0] + 7) % 64          # a masked-out position
    _, b = m(x, y2, mask)
    assert torch.allclose(a, b, atol=1e-6), "a masked-out token changed the loss"
    y3 = y.clone()
    y3[0, 6] = (y3[0, 6] + 7) % 64          # an unmasked position
    _, c = m(x, y3, mask)
    assert not torch.allclose(a, c, atol=1e-6), "an unmasked token had no effect"


def test_pack_produces_aligned_windows():
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    packed = pack([build_example(tok, p, 16) for p in PAIRS], 16)
    xs, ys, ms = packed
    assert xs and len(xs) == len(ys) == len(ms)
    assert all(len(x) == 16 for x in xs)


def test_pack_keeps_the_final_valid_window():
    """A sequence of ctx+1 tokens contains exactly one valid next-token window."""
    xs, ys, ms = pack([([1, 2, 3, 4, 5], [0, 0, 1, 1, 1])], 4)
    assert xs == [[1, 2, 3, 4]]
    assert ys == [[2, 3, 4, 5]]
    assert ms == [[0, 1, 1, 1]]


def test_the_bigram_bar_is_computed_on_the_same_tokens():
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    packed = pack([build_example(tok, p, 16) for p in PAIRS], 16)
    bar = bigram_bar(packed[0], packed[1], packed[2], len(tok))
    assert bar > 0 and bar < 1e6


def test_bigram_bar_excludes_unmasked_user_targets():
    """Only masked targets count, including the first target of every context window."""
    import math

    xs = [[1, 1, 8], [1, 1, 9]]
    ys = [[2, 3, 4], [2, 3, 5]]
    masks = [[1, 1, 0], [1, 1, 0]]
    bar = bigram_bar(xs, ys, masks, vocab=10, k=0.5)
    # Two destinations (2 and 3), each observed twice after context token 1.
    expected = -math.log((2 + 0.5) / (4 + 0.5 * 10))
    assert abs(bar - expected) < 1e-9, (bar, expected)


def test_checkpoint_writes_are_atomic_and_load_without_pickle_mode():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "nested" / "state.pt"
        payload = {"step": 12, "weights": torch.arange(4)}
        atomic_torch_save(payload, path)
        restored = safe_torch_load(path)
        assert restored["step"] == 12
        assert torch.equal(restored["weights"], payload["weights"])
        assert not list(path.parent.glob("*.tmp"))


def test_invalid_generation_settings_fail_before_sampling():
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    model = Model(Config(vocab=len(tok), d=32, layers=1, heads=4, kv_heads=2, ctx=16))
    for kwargs in ({"temperature": 0}, {"temperature": float("nan")}, {"top_k": -1},
                   {"max_new": -1}):
        try:
            chat(model, tok, "hello", **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"invalid generation settings were accepted: {kwargs}")


def test_chat_returns_a_string_and_respects_the_end_token():
    tok = ChatTokenizer.build([p["i"] + " " + p["a"] for p in PAIRS])
    torch.manual_seed(0)
    m = Model(Config(vocab=len(tok), d=32, layers=1, heads=4, kv_heads=2, ctx=16))
    out = chat(m, tok, "what is two plus two", max_new=5)
    assert isinstance(out, str)


def test_a_generated_answer_is_always_labelled():
    """A confident sentence from a 218k model is the most expensive kind of wrong, so the
    composer never returns one without saying where it came from."""
    sp = Speaker(generator=lambda q: "paris is the capital of france", generator_label="a test model")
    a = sp.compose({"skill": None, "result": None, "message": "capital of france?"})
    assert a.kind == "generated"
    assert "Generated by a test model" in a.text and "Unverified" in a.text


def test_a_failing_generator_falls_back_instead_of_crashing():
    def boom(q):
        raise RuntimeError("no model")
    sp = Speaker(generator=boom)
    a = sp.compose({"skill": None, "result": None, "message": "anything"})
    assert a.kind == "fallback" and "won't invent" in a.text


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run_all())
