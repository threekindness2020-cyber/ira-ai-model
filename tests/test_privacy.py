"""Privacy: his data does not leave, one exception, and no exception for credentials."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai.privacy import (Data, Dest, audit_line, classify_text, may_send, may_share, redact,
                            safe_for_log)
from ira_ai.policy import Outcome


def test_local_work_is_always_fine():
    for d in Data:
        assert may_send(data=d, dest=Dest.LOCAL), d


def test_a_private_repo_he_owns_is_inside_the_boundary():
    for d in (Data.PERSONAL, Data.EMOTIONAL, Data.MEMORY, Data.CODE):
        assert may_send(data=d, dest=Dest.PRIVATE_REPO), d


def test_his_data_needs_his_yes_before_an_external_service():
    for d in (Data.PERSONAL, Data.EMOTIONAL, Data.MEMORY, Data.CODE):
        assert not may_send(data=d, dest=Dest.EXTERNAL_SERVICE), d
        assert may_send(data=d, dest=Dest.EXTERNAL_SERVICE, permission_for_this_data=True), d


def test_his_data_needs_his_yes_before_the_public_web():
    for d in (Data.PERSONAL, Data.EMOTIONAL, Data.MEMORY, Data.CODE):
        assert not may_send(data=d, dest=Dest.PUBLIC_WEB), d


def test_public_data_is_not_gated():
    assert may_send(data=Data.PUBLIC, dest=Dest.PUBLIC_WEB)
    assert may_send(data=Data.PUBLIC, dest=Dest.EXTERNAL_SERVICE)


def test_outbound_classifier_separates_public_and_private_contexts():
    assert classify_text("Who described the Ebbinghaus forgetting curve?") is Data.PUBLIC
    assert classify_text("tell me about the speed of light") is Data.PUBLIC
    assert classify_text("what is my home address?") is Data.PERSONAL
    assert classify_text("Address: 221B Baker Street") is Data.PERSONAL
    assert classify_text("PIN code 380001") is Data.PERSONAL
    assert classify_text("I feel overwhelmed") is Data.EMOTIONAL
    assert classify_text("remember when we discussed this?") is Data.MEMORY
    assert classify_text("please review my code") is Data.CODE
    assert classify_text("api_key=sk-12345678901234567890") is Data.CREDENTIAL


def test_non_text_outbound_payloads_fail_closed():
    assert classify_text(None) is Data.PERSONAL


def test_credentials_never_leave_even_with_permission():
    """The single hard line: a key is not a document, and a leak is not revertible."""
    for dest in (Dest.PRIVATE_REPO, Dest.EXTERNAL_SERVICE, Dest.PUBLIC_WEB):
        for perm in (False, True):
            d = may_share(Data.CREDENTIAL, dest, permission_for_this_data=perm)
            assert d.outcome is Outcome.REFUSE, (dest, perm, d)
            assert not d.allowed


def test_redaction_catches_the_shapes_that_matter():
    cases = {
        "mail me at aryan@example.com": "aryan@example.com",
        "call 9876543210": "9876543210",
        "token ghp_abcdefghijklmnopqrstuvwxyz123456": "ghp_",
        "key AKIAABCDEFGHIJKLMNOP": "AKIA",
        "password: hunter2": "hunter2",
    }
    for text, secret in cases.items():
        out = redact(text)
        assert secret not in out, (text, out)
        assert "<" in out, (text, out)


def test_redaction_keeps_ordinary_text_readable():
    s = "the model beat the bigram by 0.62 nats on 147,600 held-out tokens"
    assert redact(s) == s, redact(s)


def test_safe_for_log_walks_nested_structures():
    payload = {"user": "a@b.com", "turns": [{"note": "password: xyz"}], "n": 3}
    out = safe_for_log(payload)
    assert out["user"] == "<email>"
    assert out["turns"][0]["note"] == "<secret>"
    assert out["n"] == 3


def test_the_audit_line_is_redacted_by_construction():
    d = may_share(Data.PERSONAL, Dest.EXTERNAL_SERVICE)
    line = audit_line(Data.PERSONAL, Dest.EXTERNAL_SERVICE, d)
    assert "refuse" in line and "personal" in line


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
