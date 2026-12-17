from citations import verify_answer
from rag_engine import GroundedAnswerer, Index, Passage

RETURNS = Passage("returns", "Refunds are issued within thirty days for unopened items.")
WARRANTY = Passage("warranty", "Inverters carry a five year warranty.")
SOURCES = [RETURNS, WARRANTY]


def test_supported_claim_with_number_word_agreement():
    report = verify_answer("Refunds are issued within 30 days [returns].", SOURCES)
    assert report.supported
    assert report.coverage == 1.0


def test_number_mismatch_is_unsupported():
    report = verify_answer("Refunds are issued within 7 days [returns].", SOURCES)
    assert not report.supported
    assert "number mismatch" in report.claims[0].reasons


def test_wrong_citation_is_unsupported():
    report = verify_answer("Refunds are issued within thirty days [warranty].", SOURCES)
    assert not report.supported
    assert "low lexical support" in report.claims[0].reasons


def test_missing_and_unknown_citations_are_unsupported():
    missing = verify_answer("Refunds are issued within thirty days.", SOURCES)
    unknown = verify_answer("Refunds are issued within thirty days [missing].", SOURCES)
    assert "missing citation" in missing.claims[0].reasons
    assert "unknown citation missing" in unknown.claims[0].reasons


def test_negation_mismatch_is_unsupported():
    report = verify_answer("Refunds are not issued within thirty days [returns].", SOURCES)
    assert not report.supported
    assert "negation mismatch" in report.claims[0].reasons


def _answerer(generated):
    index = Index()
    index.add_many(
        {
            "returns": "Refunds are issued within thirty days for unopened items.",
            "warranty": "Inverters carry a five year warranty.",
        }
    )
    return GroundedAnswerer(
        index,
        generate=lambda question, passages: generated,
        strict_citations=True,
    )


def test_strict_mode_abstains_on_unsupported_generation():
    answer = _answerer("Refunds are issued within 7 days [returns].").ask(
        "Within how many days are refunds issued?"
    )
    assert answer.abstained
    assert answer.reason == "unsupported_generation"
    assert answer.verification is not None
    assert not answer.verification.supported


def test_strict_mode_answers_supported_generation():
    answer = _answerer("Refunds are issued within thirty days [returns].").ask(
        "Within how many days are refunds issued?"
    )
    assert not answer.abstained
    assert answer.verification.supported
