from __future__ import annotations

import json
import re
import re
from pathlib import Path

from citation_pipeline import (
    NO_ANSWER,
    CitationRAG,
    NoRelevantResults,
    best_supported_chunk,
    cite_facts,
    supported_claims,
)
from rag_pipeline import tokenize

STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "and", "for", "per", "what", "how", "many", "who", "when", "does", "do", "i", "that", "with", "from", "their", "each", "may", "up", "can"}


def read_golden(path: str = "golden.jsonl") -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def baseline_answer(rag: CitationRAG, question: str) -> tuple[str, list]:
    context = rag.retrieve(question, 4)
    if not context:
        return NO_ANSWER, context
    best = best_supported_chunk(question, context)
    return cite_facts(best.chunk.text, best.citation), context


def answer_relevancy(answer: str, reference: str, is_unanswerable: bool) -> float:
    if is_unanswerable:
        return 1.0 if answer == NO_ANSWER else 0.0
    clean_answer = re.sub(r"\[Source:.*?\]", "", answer)
    actual = set(tokenize(clean_answer)) - STOP
    expected = set(tokenize(reference)) - STOP
    if not actual or not expected:
        return 0.0
    precision = len(actual & expected) / len(actual)
    recall = len(actual & expected) / len(expected)
    return 2 * precision * recall / max(1e-12, precision + recall)


def evaluate_case(row: dict, answer: str, context: list) -> dict[str, float]:
    unanswerable = row["type"] == "unanswerable"
    claims = supported_claims(answer, context)
    faithfulness = 1.0 if unanswerable and answer == NO_ANSWER else sum(ok for _, ok in claims) / len(claims) if claims else (1.0 if answer == NO_ANSWER else 0.0)
    relevancy = answer_relevancy(answer, row["answer"], unanswerable)
    gold_sources = {(s["source"], int(s["page"])) for s in row["sources"]}
    context_sources = {(item.source, item.page) for item in context}
    if unanswerable:
        precision = 1.0 if not context else 0.0
        recall = precision
    else:
        relevant_count = len(gold_sources & context_sources)
        precision = relevant_count / len(context_sources) if context_sources else 0.0
        recall = relevant_count / len(gold_sources) if gold_sources else 0.0
    return {
        "faithfulness": faithfulness,
        "answer_relevancy": relevancy,
        "context_precision": precision,
        "context_recall": recall,
    }


def run() -> None:
    rows = read_golden()
    assert len(rows) == 15
    assert sum(row["type"] == "simple" for row in rows) == 8
    assert sum(row["type"] == "multi_chunk" for row in rows) == 4
    assert sum(row["type"] == "unanswerable" for row in rows) == 3
    rag = CitationRAG()
    results = {"before": [], "after": []}
    outputs: dict[str, dict] = {}
    for row in rows:
        before_answer, before_context = baseline_answer(rag, row["question"])
        try:
            after = rag.answer(row["question"])
            after_answer = after["answer"]
        except NoRelevantResults:
            after_answer = NO_ANSWER
        after_context = rag.retrieve_question(row["question"], 4)
        results["before"].append(evaluate_case(row, before_answer, before_context))
        results["after"].append(evaluate_case(row, after_answer, after_context))
        outputs[row["id"]] = {"question": row["question"], "before": before_answer, "after": after_answer}

    metric_names = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    averages = {
        stage: {metric: sum(case[metric] for case in results[stage]) / len(rows) for metric in metric_names}
        for stage in ("before", "after")
    }
    print("Dataset: 15 golden questions (8 simple, 4 multi-chunk, 3 unanswerable)")
    print("Evaluator: offline lexical/support proxy for RAGAS metrics (ragas package unavailable)")
    print("\nBefore/after metrics (mean over all 15 questions):")
    print("Metric                 Before   After")
    for metric in metric_names:
        print(f"{metric:22s} {averages['before'][metric]:.3f}    {averages['after'][metric]:.3f}")

    answerable = [i for i, row in enumerate(rows) if row["type"] != "unanswerable"]
    ranked = sorted(answerable, key=lambda i: sum(results["before"][i][m] for m in metric_names) / 4)
    print("\nThree weakest baseline questions and failure classification:")
    for i in ranked[:3]:
        row = rows[i]
        expected = {(s["source"], int(s["page"])) for s in row["sources"]}
        got = {(item.source, item.page) for item in rag.retrieve(row["question"], 4)}
        before_answer = outputs[row["id"]]["before"]
        expected_terms = set(tokenize(row["answer"])) - STOP
        actual_terms = set(tokenize(re.sub(r"\[Source:.*?\]", "", before_answer))) - STOP
        answer_recall = len(expected_terms & actual_terms) / max(1, len(expected_terms))
        if expected - got or results["before"][i]["context_precision"] < 0.5:
            failure = "retrieval (low precision or a required source is missing)"
        elif answer_recall < 0.8:
            failure = "generation (single-chunk answer omitted a required fact)"
        else:
            failure = "generation (answer included extra unsupported detail)"
        print(f"{row['id']}: {failure}; before answer relevance {results['before'][i]['answer_relevancy']:.2f}; Q: {row['question']}")
    print("\nApplied fix: focused evidence selection keeps the best chunk for simple questions and retrieves each coordinated sub-question independently; generation returns the best matching sentence per part.")
    Path("golden_run.json").write_text(json.dumps({"metrics": averages, "answers": outputs}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
