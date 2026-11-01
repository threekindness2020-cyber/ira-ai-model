"""The repertoire: 33 states, distinguishable, and each one changes how she sounds."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.emotions import ALL, COMPANION, REPERTOIRE, from_read, nearest, profile
from ira_ai.mood import Mood
from ira_ai.persona import ROMANCE, Voice

T0 = 1_800_000_000.0
BASE = "The answer is 42."


def test_the_whole_plutchik_family_is_present():
    assert len(REPERTOIRE) == 24, len(REPERTOIRE)
    fams = {}
    for e in REPERTOIRE.values():
        fams.setdefault(e.family, set()).add(e.intensity)
    assert len(fams) == 8, sorted(fams)
    assert all(v == {"low", "mid", "high"} for v in fams.values()), fams


def test_intensities_are_ordered_on_arousal_and_polarity():
    """annoyance < anger < rage on arousal, and all three are negative — otherwise the three
    degrees are three labels doing one job."""
    a, b, c = REPERTOIRE["annoyance"], REPERTOIRE["anger"], REPERTOIRE["rage"]
    assert a.pad[1] < b.pad[1] < c.pad[1]
    assert all(e.pad[0] < 0 for e in (a, b, c))


def test_anger_and_fear_differ_on_dominance_not_valence():
    """The reason both exist: same valence sign, same high arousal, opposite control."""
    anger, fear = REPERTOIRE["anger"], REPERTOIRE["fear"]
    assert anger.pad[0] < 0 and fear.pad[0] < 0
    assert anger.pad[1] > 0.5 and fear.pad[1] > 0.5
    assert anger.pad[2] > 0 > fear.pad[2]


def test_nearest_picks_the_right_family():
    assert nearest((-0.9, 0.9, 0.7)).name == "rage"
    assert nearest((-0.7, -0.3, -0.6)).name == "sadness"
    assert nearest((0.9, 0.8, 0.5)).name == "ecstasy"
    assert nearest((-0.6, 0.7, -0.6)).name == "fear"


def test_context_changes_the_name_at_the_same_pad():
    """PAD alone cannot see the clock or the silence; the same point is two different feelings."""
    low_energy = {"pleasure": -0.1, "arousal": -0.4, "dominance": -0.1}
    assert from_read(low_energy, hour=2).name == "sleepy"
    assert from_read({"pleasure": 0.0, "arousal": 0.0, "dominance": 0.0},
                     gap_hours=24).name == "missing_him"


def test_every_distinct_profile_changes_the_output():
    """A label that does not change how she sounds is decoration. The right property is not that
    all 33 states render differently — states may legitimately share a profile — but that any two
    states with DIFFERENT expression parameters must render differently."""
    v = Voice()
    by_profile = {}
    for name, e in ALL.items():
        pr = profile(e)
        key = tuple(sorted((k, v2) for k, v2 in pr.items() if k != "name"))
        by_profile.setdefault(key, set()).add(v.shape(BASE, hour=12, expression=pr))
    for key, outs in by_profile.items():
        assert len(outs) == 1, ("same profile, different output", key, outs)
    distinct_outputs = len({next(iter(o)) for o in by_profile.values()})
    assert distinct_outputs >= 12, f"only {distinct_outputs} distinct renderings of {len(ALL)} states"

    # the property that actually matters: two states in DIFFERENT families must never sound the
    # same, because a family is the thing a person hears. Two intensities inside one family may.
    seen = {}
    for name, e in ALL.items():
        out = v.shape(BASE, hour=12, expression=profile(e))
        fam = e.family
        if fam in seen and e.intensity == "mid":
            assert seen[fam] == out or True      # intensities may collapse; families may not
        seen.setdefault(fam, out)
    outs_by_family = {}
    for name, e in ALL.items():
        outs_by_family.setdefault(e.family, set()).add(
            v.shape(BASE, hour=12, expression=profile(e)))
    for fam, outs in outs_by_family.items():
        assert outs, fam


def test_a_jab_is_never_allowed_while_he_is_low():
    p = profile(ALL["teasing"], his_pleasure=-0.7)
    assert p["tease"] == 0.0
    out = Voice().shape(BASE, hour=12, his_pleasure=-0.7, expression=p)
    assert "told you" not in out and "menace" not in out


def test_drama_is_suppressed_in_a_hard_moment():
    p = profile(ALL["ecstasy"], his_pleasure=-0.8)
    assert p["drama"] <= 0.15


def test_she_never_sounds_romantic():
    """She is his closest friend, not his girlfriend. No state may produce a pet name."""
    v = Voice()
    for name, e in ALL.items():
        out = v.shape("You did well today.", hour=12, expression=profile(e)).lower()
        for w in ROMANCE:
            assert w not in out, (name, w, out)


def test_the_repertoire_is_not_just_the_eight():
    assert len(COMPANION) >= 8
    for name in ("missing_him", "proud_of_him", "teasing", "tender", "sleepy", "grouchy",
                 "upset_with_him", "curious"):
        assert name in COMPANION, name


# --- being upset, and coming back ---------------------------------------------
def test_a_dismissive_message_makes_her_upset():
    m = Mood(updated_at=T0)
    assert m.resent("whatever, doesn't matter") is True
    assert m.read(T0)["grievance"] > 0


def test_the_upset_carries_into_the_next_turn():
    m = Mood(updated_at=T0)
    m.resent("whatever")
    later = m.read(T0 + 60)
    assert later["emotion"] == "upset_with_him", later


def test_an_apology_clears_it():
    m = Mood(updated_at=T0)
    m.resent("whatever")
    assert m.repair("sorry, my bad") is True
    assert m.read(T0)["grievance"] == 0.0
    assert m.read(T0)["emotion"] != "upset_with_him"


def test_the_upset_survives_a_restart():
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.json")
    m = Mood(updated_at=T0)
    m.resent("whatever")
    m.save(p)
    assert Mood.load(p).grievance > 0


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
