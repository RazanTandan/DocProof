from collections import Counter
from pathlib import Path

from docproof.answer import AnswerResult, CheckedCitation
from docproof.documents import Chunk, load_folder
from eval.run import cached_chat
from eval.scoring import (
    ManualReview,
    Question,
    auto_correct,
    likely_cause,
    load_questions,
    render_results,
    score,
    search_hit,
    summary,
)

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
QUESTIONS = load_questions()


def question(qtype: str = "answerable", **changes: object) -> Question:
    fields: dict[str, object] = {
        "id": "X01",
        "split": "holdout",
        "type": qtype,
        "question": "How many days?",
        "evidence": None if qtype == "missing" else "26 days of paid annual leave",
        "expected_facts": [] if qtype == "missing" else [["26", "twenty-six"]],
        "forbidden": [],
    }
    fields.update(changes)
    return Question(**fields)  # type: ignore[arg-type]


def result(status: str, answer: str | None, quotes_ok: list[bool] | None = None) -> AnswerResult:
    citations = [
        CheckedCitation(1, "a quote here", "doc.txt", ok, "found" if ok else "not found")
        for ok in (quotes_ok or [])
    ]
    return AnswerResult(status, answer, citations, [], None, "")  # type: ignore[arg-type]


# --- the question set follows the handoff's rules -------------------------------


def test_thirty_questions_with_the_right_types() -> None:
    assert len(QUESTIONS) == 30
    assert Counter(q.type for q in QUESTIONS) == {"answerable": 20, "missing": 6, "trick": 4}
    assert len({q.id for q in QUESTIONS}) == 30


def test_split_fifteen_and_fifteen_with_every_type_in_both() -> None:
    assert Counter(q.split for q in QUESTIONS) == {"tune": 15, "holdout": 15}
    for split in ("tune", "holdout"):
        assert {q.type for q in QUESTIONS if q.split == split} == {"answerable", "missing", "trick"}


def test_every_evidence_phrase_is_really_in_one_sample_chunk() -> None:
    chunks = load_folder(SAMPLE_DOCS, 120, 30).chunks
    for q in QUESTIONS:
        if q.type == "missing":
            assert q.evidence is None and q.expected_facts == []
        else:
            assert q.evidence is not None and q.expected_facts, q.id
            assert search_hit(q, chunks), f"{q.id}: evidence not found in any chunk"


# --- scoring ---------------------------------------------------------------------


def test_answer_with_all_expected_facts_is_correct() -> None:
    assert auto_correct(question(), result("verified", "You get 26 days."))
    assert auto_correct(question(), result("unverified", "Twenty-six days."))


def test_answer_missing_a_fact_or_with_forbidden_text_is_wrong() -> None:
    assert not auto_correct(question(), result("verified", "You get 25 days."))
    assert not auto_correct(question(), result("verified", "You get 260 days."))  # whole words
    q = question(forbidden=["never needed"])
    assert not auto_correct(q, result("verified", "26 days; receipts are never needed."))


def test_missing_questions_are_correct_only_when_not_found() -> None:
    assert auto_correct(question("missing"), result("not_found", None))
    assert not auto_correct(question("missing"), result("verified", "Probably 5 days."))


def test_not_found_on_an_answerable_question_is_wrong() -> None:
    assert not auto_correct(question(), result("not_found", None))


def test_likely_cause_explains_the_failure() -> None:
    assert "missing expected fact: 26 / twenty-six" in likely_cause(
        question(), result("verified", "25 days"), hit=True
    )
    assert "passage was sent" in likely_cause(question(), result("not_found", None), hit=True)
    assert "not in the top 4" in likely_cause(question(), result("not_found", None), hit=False)
    refusal_in_words = result("unverified", "Sorry, the passages do not say.")
    assert "instead of" in likely_cause(question("missing"), refusal_in_words, hit=None)
    invented = result("verified", "Five days.", [True])
    assert "answered although" in likely_cause(question("missing"), invented, hit=None)


def test_search_hit_uses_the_evidence_phrase() -> None:
    right = Chunk("leave.txt", None, 0, "Staff receive 26 days of paid annual leave each year.")
    wrong = Chunk("other.txt", None, 0, "Something else entirely, about laptops.")
    assert search_hit(question(), [wrong, right])
    assert not search_hit(question(), [wrong])
    assert search_hit(question("missing"), [right]) is None


def test_manual_review_overrides_the_script_and_is_recorded() -> None:
    review = ManualReview("X01", "v2", "model-a", True, "says 'twenty six' without a hyphen")
    row = score(question(), "v2", "model-a", {}, result("verified", "twenty six"), [review])
    assert row.correct and row.review == review
    other_model = score(question(), "v2", "model-b", {}, result("verified", "twenty six"), [review])
    assert not other_model.correct and other_model.review is None


def test_summary_counts_verified_but_wrong() -> None:
    hits: dict[str, bool | None] = {"hybrid": True}
    rows = [
        score(question(), "v2", "m", hits, result("verified", "26 days", [True]), []),
        score(question(), "v2", "m", hits, result("verified", "30 days", [True, False]), []),
        score(question("missing"), "v2", "m", {}, result("not_found", None), []),
    ]
    counts = summary(rows)
    assert counts["All correct"] == "2/3"
    assert counts["Answers marked verified"] == "2/3"
    assert counts["**Verified but wrong**"] == "1/2"
    assert counts["Quote check rate (real quotes)"] == "2/3"
    assert counts["Correct refusals (answer missing)"] == "1/1"


def test_report_lists_failures_and_the_small_sample_warning() -> None:
    hits: dict[str, bool | None] = {"vector": True, "keyword": False, "hybrid": True}
    rows = [
        score(question(), p, "m", hits, result("verified", answer, [True]), [])
        for p, answer in (("v1", "25 days | maybe"), ("v2", "26 days"))
    ]
    report = render_results(
        rows,
        ["v1", "v2"],
        ["vector", "keyword", "hybrid"],
        "2026-12-26",
        "chat-m",
        "embed-m",
        17,
        4,
    )
    assert "2026-12-26" in report and "chat-m" in report
    assert "Small sample" in report
    assert "v2 beat v1: 1/1 correct against 0/1" in report
    assert "25 days \\| maybe" in report  # a pipe cannot break the table
    assert "| holdout | 1/1 | 0/1 | 1/1 |" in report


# --- the reply cache ------------------------------------------------------------


def test_cached_chat_sends_each_request_once(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_chat(system: str, user: str) -> str:
        calls.append(user)
        return f"reply to {user}"

    chat = cached_chat(fake_chat, "model-a", tmp_path)
    assert chat("S", "Q1") == "reply to Q1"
    assert chat("S", "Q1") == "reply to Q1"
    assert chat("S", "Q2") == "reply to Q2"
    assert calls == ["Q1", "Q2"]
    # A different model or prompt is a different request.
    cached_chat(fake_chat, "model-b", tmp_path)("S", "Q1")
    chat("S-changed", "Q1")
    assert len(calls) == 4
