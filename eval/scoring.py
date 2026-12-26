"""Evaluation logic with no API calls: questions, scoring and the results report."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from docproof.answer import AnswerResult, quote_in_text
from docproof.documents import Chunk

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.json"
MANUAL_REVIEW_PATH = EVAL_DIR / "manual_review.json"

QuestionType = Literal["answerable", "missing", "trick"]
Split = Literal["tune", "holdout"]


@dataclass(frozen=True)
class Question:
    id: str
    split: Split
    type: QuestionType
    question: str
    evidence: str | None  # phrase from the right chunk; None when the answer is missing
    expected_facts: list[list[str]]  # every group needs one alternative in the answer
    forbidden: list[str]


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        Question(
            id=q["id"],
            split=q["split"],
            type=q["type"],
            question=q["question"],
            evidence=q["evidence"],
            expected_facts=q["expected_facts"],
            forbidden=q["forbidden"],
        )
        for q in data["questions"]
    ]


@dataclass(frozen=True)
class ManualReview:
    question_id: str
    prompt: str
    model: str
    correct: bool
    note: str


def load_manual_reviews(path: Path = MANUAL_REVIEW_PATH) -> list[ManualReview]:
    """The founder's hand checks of answers the script marked wrong (or right)."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        ManualReview(r["id"], r["prompt"], r["model"], bool(r["correct"]), r["note"])
        for r in data["reviews"]
    ]


# --- scoring one question ------------------------------------------------------


def search_hit(question: Question, chunks: list[Chunk]) -> bool | None:
    """Is the chunk holding the answer among these? None if there is no such chunk."""
    if question.evidence is None:
        return None
    return any(quote_in_text(question.evidence, chunk.text) for chunk in chunks)


def missing_facts(question: Question, answer: str) -> list[str]:
    """The expected fact groups that the answer does not contain."""
    return [
        " / ".join(group)
        for group in question.expected_facts
        if not any(quote_in_text(alternative, answer) for alternative in group)
    ]


def forbidden_found(question: Question, answer: str) -> list[str]:
    return [phrase for phrase in question.forbidden if quote_in_text(phrase, answer)]


def auto_correct(question: Question, result: AnswerResult) -> bool:
    """The script's verdict, before any manual review."""
    if question.type == "missing":
        return result.status == "not_found"
    if result.answer is None:
        return False
    return not missing_facts(question, result.answer) and not forbidden_found(
        question, result.answer
    )


def likely_cause(question: Question, result: AnswerResult, hit: bool | None) -> str:
    """A best guess at why a question failed, for the report."""
    if result.status == "unverified" and result.answer is None:
        return f"reply could not be read ({result.problem})"
    if question.type == "missing":
        if not result.citations:
            return 'gave a text reply with no citations instead of "answer": null'
        return "answered although the documents do not contain the answer"
    search_note = "" if hit else "; the right passage was not in the top 4"
    if result.answer is None:
        if hit:
            return "said not found although the right passage was sent"
        return "said not found" + search_note
    causes = []
    if missing := missing_facts(question, result.answer):
        causes.append("missing expected fact: " + "; ".join(missing))
    if found := forbidden_found(question, result.answer):
        causes.append("contains forbidden text: " + "; ".join(found))
    return ", ".join(causes) + search_note


@dataclass
class Row:
    """One question answered with one prompt."""

    question: Question
    prompt: str
    hits: dict[str, bool | None]  # search mode -> hit
    result: AnswerResult
    correct: bool
    review: ManualReview | None  # set if the founder overrode the script's verdict


def score(
    question: Question,
    prompt: str,
    model: str,
    hits: dict[str, bool | None],
    result: AnswerResult,
    reviews: list[ManualReview],
) -> Row:
    review = next(
        (r for r in reviews if (r.question_id, r.prompt, r.model) == (question.id, prompt, model)),
        None,
    )
    correct = review.correct if review else auto_correct(question, result)
    return Row(question, prompt, hits, result, correct, review)


# --- the report ----------------------------------------------------------------


def fraction(part: int, whole: int) -> str:
    return f"{part}/{whole}"


def summary(rows: list[Row]) -> dict[str, str]:
    """The measures from the handoff, as counts, for one prompt on one split."""
    answerable = [r for r in rows if r.question.type == "answerable"]
    trick = [r for r in rows if r.question.type == "trick"]
    missing = [r for r in rows if r.question.type == "missing"]
    has_answer = answerable + trick
    verified = [r for r in rows if r.result.status == "verified"]
    quotes = [c for r in rows for c in r.result.citations]
    return {
        "All correct": fraction(sum(r.correct for r in rows), len(rows)),
        "Correct answers (answer in documents)": fraction(
            sum(r.correct for r in answerable), len(answerable)
        ),
        "Trick questions handled": fraction(sum(r.correct for r in trick), len(trick)),
        "Correct refusals (answer missing)": fraction(
            sum(r.correct for r in missing), len(missing)
        ),
        "Wrong refusals (said not found, answer was there)": fraction(
            sum(r.result.status == "not_found" for r in has_answer), len(has_answer)
        ),
        "Answers marked verified": fraction(len(verified), len(rows)),
        "**Verified but wrong**": fraction(sum(not r.correct for r in verified), len(verified)),
        "Quote check rate (real quotes)": fraction(sum(c.ok for c in quotes), len(quotes)),
    }


def cell(text: str | None, limit: int = 160) -> str:
    """Make text safe for one Markdown table cell."""
    text = " ".join((text or "").split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def comparison_table(rows: list[Row], prompts: list[str]) -> list[str]:
    tables = {p: summary([r for r in rows if r.prompt == p]) for p in prompts}
    lines = ["| Measure | " + " | ".join(prompts) + " |", "|---" * (len(prompts) + 1) + "|"]
    for measure in tables[prompts[0]]:
        lines.append(f"| {measure} | " + " | ".join(tables[p][measure] for p in prompts) + " |")
    return lines


def search_table(rows: list[Row], modes: list[str]) -> list[str]:
    first_prompt = rows[0].prompt
    one_per_question = [r for r in rows if r.prompt == first_prompt and r.question.evidence]
    lines = ["| Split | " + " | ".join(modes) + " |", "|---" * (len(modes) + 1) + "|"]
    for split in ("holdout", "tune"):
        subset = [r for r in one_per_question if r.question.split == split]
        counts = [fraction(sum(bool(r.hits[m]) for r in subset), len(subset)) for m in modes]
        lines.append(f"| {split} | " + " | ".join(counts) + " |")
    lines.append("")
    for mode in modes:
        missed = [r.question.id for r in one_per_question if not r.hits[mode]]
        lines.append(f"- Missed by {mode}: {', '.join(missed) if missed else 'none'}")
    return lines


def verdict(rows: list[Row], prompts: list[str]) -> str:
    if prompts != ["v1", "v2"]:
        return "Only one prompt was run, so there is no comparison."
    holdout = [r for r in rows if r.question.split == "holdout"]
    v1 = sum(r.correct for r in holdout if r.prompt == "v1")
    v2 = sum(r.correct for r in holdout if r.prompt == "v2")
    total = len([r for r in holdout if r.prompt == "v1"])
    if v2 > v1:
        outcome = "v2 beat v1"
    elif v2 == v1:
        outcome = "v2 did not beat v1 (a tie)"
    else:
        outcome = "v2 did worse than v1"
    return (
        f"On the held-back questions, {outcome}: {v2}/{total} correct against {v1}/{total}. "
        "With 15 questions, a difference of one or two answers can be chance."
    )


def render_results(
    rows: list[Row],
    prompts: list[str],
    modes: list[str],
    date: str,
    chat_model: str,
    embedding_model: str,
    chunk_count: int,
    top_k: int,
) -> str:
    lines = [
        "# DocProof evaluation results",
        "",
        f"Generated by `eval/run.py` from a real run on **{date}**. Do not edit by hand: "
        "corrections go in `eval/manual_review.json` and the script is run again.",
        "",
        f"- Chat model: `{chat_model}`; embedding model: `{embedding_model}`",
        f"- Index: {chunk_count} chunks from `sample_docs/`; answers use hybrid search, "
        f"top {top_k} passages",
        "- 30 questions: 20 answerable, 6 with no answer in the documents, 4 tricks "
        "(false assumptions and a hidden instruction). 15 were used to tune prompt v2; "
        "15 were held back and are the main result.",
        "",
        "> **Small sample.** 15 held-back questions is too few to prove one prompt is better. "
        "Treat differences of one or two answers as noise.",
        "",
        "> **`verified` means every quote is real.** It does not prove the answer is correct. "
        "*Verified but wrong* counts the answers where the check passed and the answer was "
        "still wrong.",
        "",
        "## Main result: held-back questions (15)",
        "",
        *comparison_table([r for r in rows if r.question.split == "holdout"], prompts),
        "",
        verdict(rows, prompts),
        "",
        "## Tuning questions (15, used to improve v2)",
        "",
        *comparison_table([r for r in rows if r.question.split == "tune"], prompts),
        "",
        f"## Search hit rate: right passage in the top {top_k}",
        "",
        "Over the questions whose answer is in the documents (12 per split).",
        "",
        *search_table(rows, modes),
        "",
        "## Every failed question",
        "",
    ]
    failed = [r for r in rows if not r.correct]
    if failed:
        lines += [
            "| Question | Split | Prompt | Status | Likely cause | Answer |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(failed, key=lambda r: (r.question.split, r.question.id, r.prompt)):
            cause = likely_cause(r.question, r.result, r.hits.get("hybrid"))
            if r.review:
                cause = f"manual review: {r.review.note}"
            lines.append(
                f"| {r.question.id}: {cell(r.question.question, 80)} | {r.question.split} "
                f"| {r.prompt} | {r.result.status} | {cell(cause)} | {cell(r.result.answer)} |"
            )
    else:
        lines.append("None.")

    lines += ["", "## Manual review changes", ""]
    reviewed = [r for r in rows if r.review]
    if reviewed:
        for r in reviewed:
            assert r.review is not None
            verdict_text = "correct" if r.review.correct else "wrong"
            lines.append(
                f"- {r.question.id} ({r.prompt}): marked **{verdict_text}** by hand. "
                f"{r.review.note}"
            )
    else:
        lines.append("None: every verdict above is the script's own.")
    lines += [
        "",
        "## Limits of this evaluation",
        "",
        "- The documents and the questions were written by the same author, with AI help, "
        "for this project. Real documents are longer, messier and contradict each other.",
        "- Most questions ask for one fact stated in one sentence. A near-perfect score here "
        "says the set is too easy to separate the prompts on plain facts; the differences "
        "show up in the trick and missing-answer questions.",
        "- No *verified but wrong* answers in this run does not mean they cannot happen: a "
        "real quote can still be misread, or quoted out of context.",
        "- Each reply comes from one run at the model's default temperature. A repeat run "
        "could differ on a borderline question.",
        "",
    ]
    return "\n".join(lines)
