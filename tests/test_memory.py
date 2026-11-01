"""Memory: relevance ranks, staleness is flagged rather than believed, curation drops noise."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.memory import DAY, Memory

NOW = 1_800_000_000.0


def _mem():
    m = Memory(stale_after_days=30, half_life_days=14)
    m.add("the checkpoint resolves to models/ira-lang-books.json.gz", scope="repo",
          source="paths.py", verified_at=NOW - 1 * DAY, now=NOW)
    m.add("training is switched off until Aryan turns it back on", scope="policy",
          source="DECISIONS.md", verified_at=NOW - 2 * DAY, now=NOW)
    m.add("the loader lives in utils/loader.py", scope="repo",
          source="old note", verified_at=NOW - 120 * DAY, now=NOW)
    return m


def test_relevant_items_rank_first():
    m = _mem()
    r = m.retrieve("where does the checkpoint resolve", now=NOW)
    assert r, "nothing retrieved"
    assert "checkpoint" in r[0].item.text, r[0].item.text


def test_a_stale_item_is_flagged_not_hidden():
    """It must still be retrievable -- it may be the only thing on the topic -- but it
    arrives as a hypothesis, not as a fact."""
    m = _mem()
    r = m.retrieve("where does the loader live", now=NOW)
    assert r, "the stale item vanished; a missing fact is worse than a flagged one"
    assert r[0].stale is True and r[0].as_hypothesis is True
    assert "STALE" in r[0].why


def test_fresh_items_are_not_flagged():
    m = _mem()
    r = m.retrieve("training switched off", now=NOW)
    assert r and r[0].stale is False


def test_retrieval_uses_verification_time_not_write_time():
    """An item written today but verified a year ago is stale; the reverse is not."""
    m = Memory(stale_after_days=30)
    m.add("verified long ago about routers", verified_at=NOW - 400 * DAY, now=NOW)
    m.add("written long ago but verified now about switches", verified_at=NOW,
          now=NOW - 400 * DAY)
    old = m.retrieve("routers", now=NOW)[0]
    new = m.retrieve("switches", now=NOW)[0]
    assert old.stale and not new.stale


def test_curation_drops_duplicates_and_keeps_everything_else():
    m = Memory()
    m.add("same note", verified_at=NOW, now=NOW)
    m.add("Same   note", verified_at=NOW, now=NOW)
    m.add("a different note", verified_at=NOW, now=NOW)
    out = m.curate(now=NOW)
    assert out["dropped"] == 1 and out["kept"] == 2, out


def test_curation_drops_old_unused_but_not_a_verified_negative():
    m = Memory()
    old = m.add("ancient unused trivia", verified_at=NOW - 200 * DAY, now=NOW - 200 * DAY)
    old.uses = 0
    keep = m.add("ancient but verified negative result", verified_at=NOW - 200 * DAY,
                 now=NOW - 200 * DAY)
    keep.uses = 3
    out = m.curate(now=NOW, max_age_days=90, unused_days=30)
    assert out["kept"] == 1 and out["dropped"] == 1, out
    assert "verified negative" in m.items[0].text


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
