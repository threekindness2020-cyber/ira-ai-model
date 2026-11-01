"""The bar itself. If these are wrong, every model judgement downstream is wrong."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

from ira_ai import baselines, tokenizer

TEXT = ("the quick brown fox jumps over the lazy dog. " * 60)


def test_byte_tokenizer_round_trips_every_script():
    for s in ["hello", "नमस्ते", "தமிழ்", "🙂", "code: x = 1\n"]:
        assert tokenizer.decode(tokenizer.encode(s)) == s, s


def test_byte_vocab_is_256():
    assert tokenizer.vocab_size() == 256
    assert max(tokenizer.encode("\u00ff\u00ff")) < 256


def test_uniform_is_log_vocab():
    assert abs(baselines.uniform_loss(256) - math.log(256)) < 1e-12
    assert baselines.uniform_loss(1) == math.log(2), "never log(0)"


def test_bigram_beats_unigram_beats_uniform_on_structured_text():
    ids = tokenizer.encode(TEXT)
    train, held = baselines.split(ids)
    u = baselines.uniform_loss(256)
    uni = baselines.unigram_loss(train, held, 256)
    bi = baselines.bigram_loss(train, held, 256)
    assert uni < u, (uni, u)
    assert bi < uni, (bi, uni)


def test_split_is_contiguous_blocks_and_covers_everything():
    ids = list(range(1000))
    train, held = baselines.split(ids, held_frac=0.2, blocks=10)
    assert len(held) > 0 and len(train) > 0
    assert len(train) + len(held) == len(ids)
    assert len(held) <= 0.25 * len(ids)


def test_verdict_refuses_a_model_that_loses_to_the_bigram():
    base = {"uniform": 5.5452, "unigram": 4.2, "bigram": 2.6}
    assert baselines.verdict(5.6, base)["state"] == "NO BETTER THAN UNIGRAM"
    v = baselines.verdict(3.5, base)   # between the bigram (2.6) and the unigram (4.2)
    assert v["state"] == "BEATS UNIGRAM, LOSES TO BIGRAM" and not v["pass"], v
    v = baselines.verdict(2.1, base)
    assert v["state"] == "USES CONTEXT" and v["pass"] and v["vs_bigram"] > 0, v


def test_the_known_bad_number_is_caught():
    """The exact failure this file exists for: 5.6396 read against ln(282) looks fine;
    against a bigram it is three nats worse. The verdict must say so."""
    base = {"uniform": math.log(282), "unigram": 4.9, "bigram": 2.5978}
    v = baselines.verdict(5.6396, base)
    assert not v["pass"]
    assert v["vs_bigram"] < -3.0, v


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
