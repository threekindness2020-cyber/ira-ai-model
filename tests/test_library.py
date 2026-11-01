"""The library: BM25 retrieval over a corpus, with the book named on every hit."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ira_ai import library

CORPUS = {
    "anatomy": ("The brachial plexus is formed by the ventral rami of C5 to T1. "
                "It supplies the upper limb. The cords are named for their relation to the "
                "axillary artery. Injuries produce characteristic patterns of weakness."),
    "histology": ("Hyaline cartilage has a glassy matrix and is the commonest type. "
                  "Elastic cartilage contains elastic fibres and is found in the pinna. "
                  "Fibrocartilage has dense collagen bundles and resists compression."),
}


def _lib():
    lib = library.Library()
    for name, text in CORPUS.items():
        lib.add(name, text)
    return lib


def test_a_query_finds_the_right_book():
    lib = _lib()
    hits = lib.search("hyaline cartilage matrix", k=2)
    assert hits and hits[0].source == "histology", [h.source for h in hits]


def test_every_hit_names_its_source():
    lib = _lib()
    for h in lib.search("brachial plexus", k=3):
        assert h.source in CORPUS, h.source


def test_a_query_with_no_terms_finds_nothing():
    lib = _lib()
    assert lib.search("") == []
    assert lib.search("the of and") == []


def test_the_same_book_twice_is_indexed_once():
    """A book under two names doubled its weight and returned the same passage twice."""
    lib = library.Library()
    lib.add("a", CORPUS["anatomy"])
    lib.add("a-copy", CORPUS["anatomy"])
    assert lib.stats()["books"] == 1, lib.stats()


def test_a_contents_page_is_not_indexed():
    """A table of contents contains every term and answers none of them."""
    toc = "\n\n" + "\n".join(f"Chapter {i}: The brachial plexus and its branches" for i in range(1, 14))
    lib = library.Library()
    lib.add("book", "Real prose about the limb sits here and continues for a while.\n\n" + toc)
    hits = lib.search("brachial plexus branches")
    assert all("Chapter" not in h.passage for h in hits), [h.passage[:60] for h in hits]


def test_answer_returns_a_sentence_and_a_source():
    lib = _lib()
    a = lib.answer("elastic cartilage pinna")
    assert a["found"] is True
    assert a["hits"] and a["hits"][0]["source"] == "histology"
    assert "pinna" in a["hits"][0]["sentence"].lower()


def test_answer_says_so_when_nothing_matches():
    lib = _lib()
    a = lib.answer("quantum chromodynamics")
    assert a["found"] is False and "nothing" in a["says"].lower()


def test_the_index_survives_a_round_trip():
    import tempfile
    lib = _lib()
    p = os.path.join(tempfile.mkdtemp(), "index.json")
    lib.save(p)
    back = library.Library.load(p)
    assert back.stats()["passages"] == lib.stats()["passages"]
    assert back.search("brachial plexus")[0].source == "anatomy"


def test_chunks_overlap_so_an_answer_is_not_cut_in_half():
    text = "\n\n".join(f"Paragraph {i} discusses the axillary artery in some detail here." * 3
                       for i in range(6))
    parts = library.chunks(text, target=300, overlap=60)
    assert len(parts) > 1
    assert any(parts[i][-40:] in parts[i + 1] for i in range(len(parts) - 1)), "no overlap found"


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
