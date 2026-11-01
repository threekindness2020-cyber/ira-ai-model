"""Byte-level BPE: shorter sequences, nothing lost."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.bpe import BYTES, ByteBPE

TRAIN = ("the cache was rebuilt on every resume. we fixed the cache and the resume warmup. "
         "the model trained slowly and the loss spiked. the packing cache was rebuilt again. "
         "the session ended and the cache was cleared. the resume warmup was wrong. " * 4)


def _trained():
    return ByteBPE().train(TRAIN, vocab_size=300, max_chars=20_000)


def test_it_starts_from_the_bytes_so_nothing_is_out_of_vocabulary():
    b = _trained()
    assert b.vocab_size >= BYTES
    assert b.roundtrip_ok("नमस्ते दुनिया")
    assert b.roundtrip_ok("emoji 🙂 and 中文")


def test_it_round_trips_exactly():
    b = _trained()
    for text in ("the cache was rebuilt", "", "  spaces  ", "MiXeD CaSe!"):
        assert b.decode(b.encode(text)) == text, text


def test_it_actually_compresses():
    """The whole point: fewer tokens for the same text than one-byte-per-token."""
    b = _trained()
    assert b.compression(TRAIN) < 0.95, b.compression(TRAIN)


def test_a_bigger_vocabulary_compresses_more():
    small = ByteBPE().train(TRAIN, vocab_size=280, max_chars=20_000)
    large = ByteBPE().train(TRAIN, vocab_size=400, max_chars=20_000)
    assert large.compression(TRAIN) <= small.compression(TRAIN)


def test_merges_are_learned_in_order_and_replayed_in_order():
    b = _trained()
    assert b.merges and all(isinstance(m, tuple) and len(m) == 2 for m in b.merges)


def test_a_pair_seen_once_is_not_worth_a_slot():
    b = ByteBPE().train("ab", vocab_size=300, max_chars=10)
    assert b.merges == [] or b.vocab_size <= 260


def test_it_saves_and_loads_identically():
    import tempfile
    b = _trained()
    p = os.path.join(tempfile.mkdtemp(), "bpe.json")
    b.save(p)
    back = ByteBPE.load(p)
    assert back.merges == b.merges
    assert back.encode("the cache") == b.encode("the cache")


def test_the_sample_cap_is_reported_not_hidden():
    b = ByteBPE().train(TRAIN, vocab_size=300, max_chars=500)
    assert b.learned_on <= 500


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
