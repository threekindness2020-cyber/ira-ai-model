"""Voice: a prosody plan that is well-formed, speakable, and agrees with her state."""
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.emotions import ALL, profile
from ira_ai.voice import (expand_numbers, is_well_formed, plan, plan_for_profile, spell_number,
                          to_plain)


def test_the_markup_is_well_formed():
    """A speech service rejects malformed markup, so this is checked rather than assumed."""
    ssml = plan("The build passed. Two tests failed.")
    assert is_well_formed(ssml)
    assert ET.fromstring(ssml).tag == "speak"


def test_every_sentence_gets_terminal_punctuation():
    """An unterminated final clause loses its last word — most visibly when it is a number."""
    ssml = plan("The tax is 97500")
    assert ssml.count("<s>") == 1
    assert "." in ssml


def test_punctuation_becomes_pausing():
    ssml = plan("The build passed. The tests failed.")
    assert "<break strength=\"medium\"/>" in ssml


def test_numbers_are_spelled_or_grouped():
    assert spell_number(42) == "forty two"
    assert spell_number(1500) == "one thousand five hundred"
    assert "97 500" in expand_numbers("the tax is 97500 rupees")


def test_negation_and_numbers_are_emphasised():
    ssml = plan("I am not certain the tax is 97500.")
    assert 'level="strong"' in ssml
    assert 'level="moderate"' in ssml


def test_low_energy_speaks_slower_than_high_energy():
    slow = plan("The build passed.", energy=0.2)
    fast = plan("The build passed.", energy=0.95)
    assert 'rate="-' in slow and 'rate="+' in fast


def test_late_at_night_is_slower_and_lower():
    night = plan("The build passed.", energy=0.9, warmth=0.9, hour=1)
    day = plan("The build passed.", energy=0.9, warmth=0.9, hour=14)
    assert 'rate="-15%"' in night and 'rate="+15%"' in day
    assert 'pitch="-2st"' in night


def test_the_sound_agrees_with_the_feeling():
    """A tender state must not come out bright and fast."""
    tender = plan_for_profile("I am here.", profile(ALL["tender"]))
    ecstatic = plan_for_profile("I am here.", profile(ALL["ecstasy"]))
    assert tender != ecstatic


def test_plain_mode_uses_pause_markers():
    out = to_plain("The build passed. It was fast.", energy=0.3)
    assert "<|" in out and out.count("|>") == 1


def test_empty_input_does_not_crash():
    assert is_well_formed(plan(""))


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
