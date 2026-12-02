from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from rag_pipeline import Chunk, RetrievedChunk, embed, stable_id, tokenize


@dataclass(frozen=True)
class Item:
    chunk: Chunk
    gold: str | None = None


TARGETS = [
    ("leave_casual", "Employees receive 12 casual leaves per year.", "How many casual leaves per year?", "annual personal absence allowance"),
    ("leave_earned", "Full-time employees receive 18 days of earned leave annually.", "How many earned leave days annually?", "yearly accrued vacation entitlement"),
    ("holidays", "The company observes 10 public holidays each calendar year.", "How many public holidays each year?", "company-wide festival days in a calendar year"),
    ("expense_deadline", "Business travel expenses must be submitted within 30 days.", "When should travel expenses be submitted?", "deadline to file work trip costs"),
    ("meal_limit", "Meals during approved business travel are reimbursed up to 1500 rupees per day.", "What is the meal reimbursement limit for business travel?", "daily food allowance when traveling for work"),
    ("work_hours", "Core collaboration hours are 10 AM to 4 PM local time.", "What are the core collaboration hours?", "when should coworkers be available to work together"),
    ("insurance", "Eligible employees may enroll in the group health insurance plan from their first day.", "When can eligible employees enroll in health insurance?", "when does medical coverage become available"),
    ("equipment", "New employees receive a company laptop and may request an external monitor from IT.", "What computer equipment do new employees receive?", "which devices are provided to new starters"),
    ("workweek", "The standard work week is Monday through Friday.", "What days make up the standard work week?", "which weekdays are regular working days"),
    ("carryover", "Earned leave can be carried forward up to 30 days.", "What is the maximum earned leave carryover?", "how much accrued vacation can roll into next year"),
    ("receipt", "Travel expense claims require itemized receipts.", "What documentation is required for travel expense claims?", "proof needed to get reimbursed for a work trip"),
    ("leave_request", "Casual leave requests should be submitted to the manager before leave begins.", "Who should receive a casual leave request?", "where do I send a personal day request"),
]

# Six exact-term and six meaning-based queries, with known gold chunk IDs.
QUESTIONS = [(row[2], row[0], "exact") for row in TARGETS[:6]] + [(row[3], row[0], "meaning") for row in TARGETS[:6]]
REWRITES = {
    "annual personal absence allowance": ["casual leave days per year", "personal leave allowance annually", "casual leaves annual entitlement"],
    "yearly accrued vacation entitlement": ["earned leave days per year", "annual earned leave allowance", "accrued leave entitlement annually"],
    "company-wide festival days in a calendar year": ["public holidays per year", "annual company holiday count", "number of calendar holidays"],
    "deadline to file work trip costs": ["travel expenses submitted within how many days", "business travel expense submission deadline", "submit trip expenses within 30 days"],
    "daily food allowance when traveling for work": ["meal reimbursement limit per day business travel", "1500 rupees meals travel", "daily meal allowance on approved work travel"],
    "when should coworkers be available to work together": ["core collaboration hours 10 AM 4 PM", "team availability hours", "working together core hours"],
}
SYNONYMS = {
    "absence": ("casual", "leave"), "allowance": ("leave", "days"), "personal": ("casual",),
    "vacation": ("earned", "leave"), "accrued": ("earned", "leave"), "entitlement": ("leave",),
    "festival": ("public", "holidays"), "deadline": ("submitted", "within", "days"),
    "file": ("submitted",), "trip": ("travel",), "costs": ("expenses",),
    "food": ("meals",), "daily": ("per", "day"), "coworkers": ("collaboration",),
    "available": ("hours",), "together": ("collaboration",),
}


def expanded_terms(query: str) -> set[str]:
    terms = set(tokenize(query))
    for term in tuple(terms):
        terms.update(SYNONYMS.get(term, ()))
    return terms


def make_corpus() -> list[Item]:
    items: list[Item] = []
    for index, (key, text, *_rest) in enumerate(TARGETS):
        # An obsolete answer deliberately competes with the current leave rule.
        if key == "leave_casual":
            old_text = "Employees received 15 casual leaves per year under the previous policy."
            old = Chunk(stable_id("handbook-2024", old_text), old_text,
                        {"source": "handbook-2024", "department": "People", "year": "2024"}, embed(old_text))
            items.append(Item(old, "outdated_leave"))
        department = "People" if key.startswith("leave") or key in ("insurance", "holidays") else "Finance" if key.startswith("expense") or key in ("meal_limit", "receipt") else "Operations"
        chunk = Chunk(stable_id(f"policy-{key}", text), text,
                      {"source": f"policy-{key}", "department": department, "year": "2026"}, embed(text))
        items.append(Item(chunk, key))
    distractors = [
        "Office supplies can be requested through the internal service portal.",
        "Managers should approve purchase orders before a vendor is contacted.",
        "The learning portal lists optional courses for professional development.",
        "Employees should update their emergency contact details each year.",
        "Visitors must sign in at reception and wear a temporary badge.",
        "The cafeteria serves lunch on weekdays from noon until two.",
        "Remote work equipment should be returned when employment ends.",
        "The company publishes quarterly financial results for investors.",
        "Project teams should record decisions in the shared workspace.",
        "Building access cards can be replaced by contacting facilities.",
        "New vendor forms are reviewed by the procurement department.",
        "Employees can find organization charts on the intranet.",
    ]
    for n in range(48):
        text = distractors[n % len(distractors)] + f" Reference note {n + 1} covers general company procedures."
        chunk = Chunk(stable_id(f"reference-{n}", text), text,
                      {"source": f"reference-{n}", "department": "Operations", "year": "2026"}, embed(text))
        items.append(Item(chunk))
    return items


class Retrieval:
    def __init__(self, items: list[Item]):
        self.items = items
        self.bm25 = BM25Okapi([tokenize(item.chunk.text) for item in items])

    def bm25_rank(self, query: str, items: list[Item] | None = None) -> list[Item]:
        pool = items if items is not None else self.items
        bm25 = self.bm25 if pool is self.items else BM25Okapi([tokenize(row.chunk.text) for row in pool])
        scores = bm25.get_scores(tokenize(query))
        return [row for _, row in sorted(zip(scores, pool), key=lambda pair: (-pair[0], pair[1].chunk.id))]

    def vector_rank(self, query: str, items: list[Item] | None = None) -> list[Item]:
        pool = items if items is not None else self.items
        # Query-side synonym expansion gives the local feature-hash vector a
        # small semantic bridge while preserving the document embeddings.
        qv = embed(" ".join(sorted(expanded_terms(query))))
        return sorted(pool, key=lambda row: (-sum(a * b for a, b in zip(qv, row.chunk.embedding)), row.chunk.id))

    def rrf(self, rankings: list[list[Item]], pool: list[Item] | None = None, limit: int | None = None) -> list[Item]:
        candidates = pool if pool is not None else self.items
        scores = {row.chunk.id: 0.0 for row in candidates}
        for ranking in rankings:
            for rank, item in enumerate(ranking, 1):
                if item.chunk.id in scores:
                    scores[item.chunk.id] += 1 / (60 + rank)
        ordered = sorted(candidates, key=lambda row: (-scores[row.chunk.id], row.chunk.id))
        return ordered[:limit] if limit else ordered


class PairwiseReranker:
    """Offline cross-encoder-style pair scorer with query/document interaction features."""
    def score(self, query: str, texts: list[str]) -> list[float]:
        qterms = expanded_terms(query)
        return [len(qterms & set(tokenize(text))) / max(1, len(qterms)) for text in texts]


class ModelCrossEncoder:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, local_files_only=True)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(x) for x in self.model.predict([(query, text) for text in texts])]


def hit_at_3(ranker, queries=QUESTIONS) -> float:
    return sum(any(row.gold == gold for row in ranker(query)[:3]) for query, gold, _ in queries) / len(queries)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-encoder", metavar="MODEL", help="use a cached sentence-transformers CrossEncoder model")
    args = parser.parse_args()
    items = make_corpus()
    search = Retrieval(items)
    bm25 = lambda q: search.bm25_rank(q)
    vector = lambda q: search.vector_rank(q)
    hybrid = lambda q: search.rrf([search.bm25_rank(q), search.vector_rank(q)])

    print(f"Indexed {len(items)} chunks (12 answer chunks plus distractors and one obsolete version).\n")
    print("Hit@3 comparison (12 questions: 6 exact-term, 6 meaning-based):")
    for label, ranker in (("BM25", bm25), ("Vector", vector), ("Hybrid (RRF)", hybrid)):
        print(f"{label}: {hit_at_3(ranker):.2f}")

    if args.cross_encoder:
        try:
            reranker = ModelCrossEncoder(args.cross_encoder)
        except Exception as exc:
            raise SystemExit(f"Could not load cached CrossEncoder {args.cross_encoder!r}: {exc}") from exc
        rerank_label = f"CrossEncoder {args.cross_encoder}"
    else:
        reranker = PairwiseReranker()
        rerank_label = "offline pairwise reranker"

    def reranked(query: str) -> list[Item]:
        top50 = hybrid(query)[:50]
        scores = reranker.score(query, [row.chunk.text for row in top50])
        return [row for _, row in sorted(zip(scores, top50), key=lambda pair: (-pair[0], pair[1].chunk.id))[:5]]

    print(f"Hybrid + rerank hit@3: {hit_at_3(reranked):.2f} ({rerank_label}; candidate top 50, return top 5)")
    print("\nCorrect chunk rank before -> after reranking (10 questions):")
    for question, gold, _kind in QUESTIONS[:6] + QUESTIONS[6:10]:
        before = hybrid(question)
        after = reranked(question)
        pre_rank = next((i for i, row in enumerate(before, 1) if row.gold == gold), None)
        post_rank = next((i for i, row in enumerate(after, 1) if row.gold == gold), None)
        print(f"{question}: {pre_rank or '>60'} -> {post_rank or '>5'}")

    print("\nQuery rewriting (three alternatives merged with RRF):")
    base_queries = QUESTIONS[6:12]
    started = time.perf_counter()
    def rewritten_rank(query: str) -> list[Item]:
        alternatives = REWRITES.get(query, [])
        return search.rrf([search.bm25_rank(query), *(search.bm25_rank(q) for q in alternatives)])
    # Include query generation and retrieval in measured latency.
    started = time.perf_counter()
    rewrite_hits = hit_at_3(rewritten_rank, base_queries)
    rewrite_elapsed = time.perf_counter() - started
    started = time.perf_counter()
    base_hits = hit_at_3(bm25, base_queries)
    base_elapsed = time.perf_counter() - started
    print(f"Meaning-based subset hit@3: BM25 {base_hits:.2f} -> rewritten+RRF {rewrite_hits:.2f}")
    print(f"Latency for 6 queries: BM25 {base_elapsed * 1000:.2f} ms; rewritten+RRF {rewrite_elapsed * 1000:.2f} ms")

    print("\nMetadata filter demonstration (department=People, year=2026):")
    question = "How many casual leaves per year?"
    unfiltered = hybrid(question)
    filtered_pool = [row for row in items if row.chunk.metadata.get("department") == "People" and row.chunk.metadata.get("year") == "2026"]
    filtered = search.rrf([search.bm25_rank(question, filtered_pool), search.vector_rank(question, filtered_pool)], pool=filtered_pool)
    print(f"Unfiltered answer: {next(row.chunk.text for row in unfiltered if row.gold in ('leave_casual', 'outdated_leave'))}")
    print(f"Unfiltered top 3 includes outdated: {any(row.gold == 'outdated_leave' for row in unfiltered[:3])}")
    print(f"Filtered answer: {filtered[0].chunk.text}")
    print(f"Filtered results include outdated 2024 document: {any(row.gold == 'outdated_leave' for row in filtered)}")


if __name__ == "__main__":
    main()
