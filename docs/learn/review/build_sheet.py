"""Build the human review sheet for ragkit's keyword-free EU question set.

Reads ragkit's question file and corpus (read-only) and writes:
- eu-nokw-sheet.md: one card per question with the cited legal text
- eu-nokw-verdicts.csv: one row per question for your verdicts

Run from this folder:
    python3 build_sheet.py
"""

import csv
import json
import re
from pathlib import Path

RAGKIT = Path.home() / "Desktop/tue/coding/ragkit/src/ragkit/data"
QUESTIONS = RAGKIT / "qa_eu_nokw.jsonl"
CORPUS = RAGKIT / "corpus_eu"
HERE = Path(__file__).parent


def load_questions():
    with QUESTIONS.open() as handle:
        return [json.loads(line) for line in handle]


def cited_paragraph(provenance):
    """Return the numbered paragraph a provenance id like 'reg_x_art22#2' points to."""
    doc_id, _, number = provenance.partition("#")
    text = (CORPUS / f"{doc_id}.md").read_text()
    if not number:
        return text
    # Paragraphs in the corpus start with "2. " at the beginning of a line.
    pattern = rf"^{number}\.\s.*?(?=^\d+\.\s|\Z)"
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    if match is None:
        return text
    return match.group(0).strip()


def question_card(index, question):
    lines = [
        f"## Q{index:02d} ({question['type']})",
        "",
        f"**Question:** {question['q']}",
        "",
        f"**Gold article:** `{', '.join(question['relevant_doc_ids'])}`",
        "",
        f"**Gold answer:** {question['answer']}",
        "",
        f"**Decoys (should NOT answer it):** `{', '.join(question['decoys'])}`",
        "",
        f"**Sonnet review:** gold answers = {question['sonnet'].get('gold_answers')}, "
        f"ambiguity = {question['sonnet'].get('ambiguity')}",
        "",
        f"**Drafter's review note:** {question.get('review_note') or '(none)'}",
        "",
    ]
    for source in question["provenance"]:
        lines += [
            "<details><summary>Cited text: " + source + "</summary>",
            "",
            "```text",
            cited_paragraph(source),
            "```",
            "",
            "</details>",
            "",
        ]
    # The gold answer may claim more than the cited paragraph, so show whole articles too.
    for doc_id in question["relevant_doc_ids"]:
        lines += collapsed_block(f"Full gold article: {doc_id}", article_text(doc_id))
    for doc_id in question["decoys"]:
        lines += collapsed_block(f"Decoy article: {doc_id}", article_text(doc_id))
    return "\n".join(lines)


def article_text(doc_id):
    return (CORPUS / f"{doc_id}.md").read_text().strip()


def collapsed_block(title, text):
    return [
        f"<details><summary>{title}</summary>",
        "",
        "```text",
        text,
        "```",
        "",
        "</details>",
        "",
    ]


def main():
    questions = load_questions()
    cards = [question_card(i, q) for i, q in enumerate(questions, start=1)]
    (HERE / "eu-nokw-sheet.md").write_text(
        "# Review sheet: keyword-free EU questions\n\n" + "\n---\n\n".join(cards)
    )

    verdicts = HERE / "eu-nokw-verdicts.csv"
    if verdicts.exists():
        # Never overwrite verdicts the reviewer may already have filled in.
        print("kept existing", verdicts.name)
    else:
        with verdicts.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "id",
                    "answerable_from_cited_text",
                    "answer_correct",
                    "decoys_do_not_answer",
                    "verdict",
                    "note",
                ]
            )
            for i in range(1, len(questions) + 1):
                writer.writerow([f"Q{i:02d}", "", "", "", "", ""])
    print("wrote", len(questions), "cards")


if __name__ == "__main__":
    main()
