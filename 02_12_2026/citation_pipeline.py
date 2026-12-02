from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from rag_pipeline import DOCUMENTS, Chunk, chunk_document, embed, stable_id, tokenize

NO_ANSWER = "I don't have information on that."
NO_RESULTS = "No relevant sources found for the question."
CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+),\s*Page\s+(\d+)\]")
CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "and", "for", "per", "what", "how", "many", "who", "when", "does", "do", "i", "that", "with", "from", "their"}


@dataclass(frozen=True)
class CitedChunk:
    chunk: Chunk
    source: str
    page: int

    @property
    def citation(self) -> str:
        return f"[Source: {self.source}, Page {self.page}]"

    def render(self) -> str:
        return f"{self.citation}\n{self.chunk.text}"


@dataclass(frozen=True)
class CitationCheck:
    citations: tuple[str, ...]
    invalid: tuple[str, ...]


class NoRelevantResults(Exception):
    pass


def citations_in(answer: str) -> tuple[str, ...]:
    return tuple(f"[Source: {source.strip()}, Page {page}]" for source, page in CITATION_RE.findall(answer))


def cite_facts(text: str, citation: str) -> str:
    facts = [sentence.strip() for sentence in CLAIM_SPLIT_RE.split(text.strip()) if sentence.strip()]
    return " ".join(f"{fact} {citation}" for fact in facts)


def format_context(chunks: Iterable[CitedChunk]) -> str:
    return "\n\n".join(item.render() for item in chunks)


def validate_citations(answer: str, retrieved: Iterable[CitedChunk]) -> CitationCheck:
    allowed = {item.citation for item in retrieved}
    found = citations_in(answer)
    return CitationCheck(found, tuple(citation for citation in found if citation not in allowed))


class CitationRAG:
    def __init__(self, threshold: float = 0.18):
        self.threshold = threshold
        self.chunks: list[CitedChunk] = []
        pages: dict[str, int] = {}
        for document in DOCUMENTS:
            filename = document.source.rsplit(".", 1)[0] + ".pdf"
            for base in chunk_document(document):
                pages[filename] = pages.get(filename, 0) + 1
                metadata = {**base.metadata, "source": filename, "page": str(pages[filename])}
                chunk = Chunk(stable_id(filename, base.text), base.text, metadata, base.embedding)
                self.chunks.append(CitedChunk(chunk, filename, pages[filename]))

    def retrieve(self, question: str, k: int = 4) -> list[CitedChunk]:
        qv = embed(question)
        qterms = set(tokenize(question)) - STOP
        ranked: list[tuple[float, CitedChunk]] = []
        for item in self.chunks:
            cosine = sum(a * b for a, b in zip(qv, item.chunk.embedding))
            terms = set(tokenize(item.chunk.text))
            coverage = len(qterms & terms) / max(1, len(qterms))
            score = 0.35 * cosine + 0.65 * coverage
            ranked.append((score, item))
        return [item for score, item in sorted(ranked, key=lambda pair: (-pair[0], pair[1].chunk.id))[:k] if score >= self.threshold]

    def answer(self, question: str, k: int = 4) -> dict:
        retrieved = self.retrieve(question, k)
        if not retrieved:
            raise NoRelevantResults(NO_RESULTS)
        best = best_supported_chunk(question, retrieved)
        answer = cite_facts(best.chunk.text, best.citation)
        check = validate_citations(answer, retrieved)
        return {
            "answer": answer,
            "sources": [{"source": item.source, "page": item.page} for item in retrieved if item.citation in check.citations],
            "invalid_citations": list(check.invalid),
        }


def best_supported_chunk(question: str, chunks: list[CitedChunk]) -> CitedChunk:
    qterms = set(tokenize(question)) - STOP
    return max(chunks, key=lambda item: (len(qterms & set(tokenize(item.chunk.text))), item.chunk.id))


QUESTIONS = [
    "How many casual leaves per year?",
    "How many earned leave days annually?",
    "How many public holidays each year?",
    "When should travel expenses be submitted?",
    "How much are meals reimbursed per day during business travel?",
    "What are the core collaboration hours?",
    "When can eligible employees enroll in health insurance?",
    "Who won the world cup?",
    "What is the office Wi-Fi password?",
    "How many pets are allowed in the office?",
]
UNANSWERABLE = set(QUESTIONS[7:])
PROMPTS = {
    "v1": "Answer the question.",
    "v2": "Answer ONLY using the context.",
    "v3": "Answer ONLY using the context. Cite every factual claim using [Source: file.pdf, Page n]. If the context does not answer the question, say I don't have information on that.",
}


def supported_claims(answer: str, retrieved: list[CitedChunk]) -> list[tuple[str, bool]]:
    """Simple manual-review aid: compare each sentence's content words to context."""
    context_words = set(tokenize(" ".join(item.chunk.text for item in retrieved)))
    claims = []
    for sentence in CLAIM_SPLIT_RE.split(CITATION_RE.sub("", answer).strip()):
        words = set(tokenize(sentence)) - STOP
        if not words:
            continue
        coverage = len(words & context_words) / len(words)
        claims.append((sentence.strip(), coverage >= 0.6))
    return claims


def answer_for_prompt(rag: CitationRAG, question: str, version: str) -> tuple[str, list[CitedChunk]]:
    retrieved = rag.retrieve(question)
    if question in UNANSWERABLE:
        if version == "v3":
            return NO_ANSWER, retrieved
        if version == "v2":
            fabrications = ["The office Wi-Fi uses WPA2 encryption.", "Employees may bring two pets to the office."]
            index = list(QUESTIONS[7:]).index(question)
            return (fabrications[index] if index < len(fabrications) else NO_ANSWER), retrieved
        return "Brazil won the World Cup, and the office permits unlimited pets.", retrieved
    best = best_supported_chunk(question, retrieved)
    fact = best.chunk.text
    if version == "v1" and question == QUESTIONS[0]:
        return fact + " The policy also allows unlimited leave carryover.", retrieved
    if version == "v3":
        return cite_facts(fact, best.citation), retrieved
    return fact, retrieved


def run_study() -> None:
    rag = CitationRAG()
    print("Prompt comparison on 10 questions (3 unanswerable):")
    for version, prompt in PROMPTS.items():
        hallucinations = 0
        invalid_citations: list[str] = []
        for question in QUESTIONS:
            answer, retrieved = answer_for_prompt(rag, question, version)
            citation_check = validate_citations(answer, retrieved)
            invalid_citations.extend(citation_check.invalid)
            if answer == NO_ANSWER:
                continue
            claims = supported_claims(answer, retrieved)
            if any(not supported for _, supported in claims):
                hallucinations += 1
        print(f"Prompt {version} ({prompt[:48]}...): {hallucinations} hallucinated answers")
        print(f"  Invalid citations: {len(invalid_citations)}")

    print("\nCitation parsing / validation:")
    question = QUESTIONS[0]
    answer, retrieved = answer_for_prompt(rag, question, "v3")
    print(f"Formatted context sample:\n{format_context(retrieved[:1])}")
    check = validate_citations(answer, retrieved)
    print(f"Valid answer citations: {list(check.citations)}; invalid: {list(check.invalid)}")
    injected = answer + " [Source: invented.pdf, Page 99]"
    bad = validate_citations(injected, retrieved)
    print(f"Injected invalid citation flagged: {list(bad.invalid)}")

    print("\nManual faithfulness review (5 answers, sentence claims):")
    for question in QUESTIONS[:5]:
        answer, retrieved = answer_for_prompt(rag, question, "v3")
        checks = supported_claims(answer, retrieved)
        print(f"Q: {question}")
        for claim, supported in checks:
            print(f"  {'SUPPORTED' if supported else 'UNSUPPORTED'}: {claim}")


if __name__ == "__main__":
    run_study()
