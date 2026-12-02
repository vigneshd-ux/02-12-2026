from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.I)
STOP_WORDS = {"what", "who", "how", "many", "did", "does", "is", "the", "a", "an", "of", "per", "year", "in", "on", "to", "when", "are", "and", "with", "should"}


@dataclass(frozen=True)
class Document:
    source: str
    text: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, str]
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def stable_id(source: str, text: str) -> str:
    """Stable across runs and independent of process hash randomization."""
    value = f"{source.strip()}\0{' '.join(tokenize(text))}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def embed(text: str, dimensions: int = 512) -> tuple[float, ...]:
    """Deterministic feature-hash embedding; suitable for this offline demo."""
    vector = [0.0] * dimensions
    terms = tokenize(text)
    for term in terms:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(x * x for x in vector))
    return tuple(x / norm for x in vector) if norm else tuple(vector)


def chunk_document(document: Document, max_tokens: int = 90, overlap: int = 15) -> list[Chunk]:
    """Split text on sentence boundaries, with a bounded token window fallback."""
    sentences = re.split(r"(?<=[.!?])\s+", document.text.strip())
    blocks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        sentence_tokens = tokenize(sentence)
        if not sentence_tokens:
            continue
        if len(sentence_tokens) > max_tokens:
            if current:
                blocks.append(" ".join(current))
                current, count = [], 0
            words = sentence.split()
            step = max(1, max_tokens - overlap)
            for start in range(0, len(words), step):
                piece = " ".join(words[start : start + max_tokens])
                if piece:
                    blocks.append(piece)
            continue
        if current and count + len(sentence_tokens) > max_tokens:
            blocks.append(" ".join(current))
            carry: list[str] = []
            carry_count = 0
            for prior in reversed(current):
                n = len(tokenize(prior))
                if carry_count + n > overlap:
                    break
                carry.insert(0, prior)
                carry_count += n
            current, count = carry, carry_count
        current.append(sentence)
        count += len(sentence_tokens)
    if current:
        blocks.append(" ".join(current))
    chunks = []
    for index, text in enumerate(blocks):
        metadata = {**document.metadata, "source": document.source, "chunk_index": str(index)}
        chunks.append(Chunk(stable_id(document.source, text), text, metadata, embed(text)))
    return chunks


class JsonVectorStore:
    """Tiny durable vector store; ids upsert, so repeated indexing is idempotent."""
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._chunks: dict[str, Chunk] = {}
        if self.path.exists():
            rows = json.loads(self.path.read_text(encoding="utf-8"))
            self._chunks = {row["id"]: Chunk(row["id"], row["text"], row["metadata"], tuple(row["embedding"])) for row in rows}

    def upsert(self, chunks: Sequence[Chunk]) -> int:
        before = len(self._chunks)
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(c) for c in self._chunks.values()], indent=2), encoding="utf-8")
        return len(self._chunks) - before

    def __len__(self) -> int:
        return len(self._chunks)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        query_vector = embed(query)
        query_terms = set(tokenize(query)) - STOP_WORDS
        scored = []
        for chunk in self._chunks.values():
            cosine = sum(a * b for a, b in zip(query_vector, chunk.embedding))
            document_terms = set(tokenize(chunk.text))
            coverage = len(query_terms & document_terms) / max(1, len(query_terms))
            # Lexical grounding tempers accidental feature-hash collisions.
            score = 0.35 * cosine + 0.65 * coverage
            scored.append(RetrievedChunk(chunk, score))
        return sorted(scored, key=lambda row: (-row.score, row.chunk.id))[:k]


def fit_context(chunks: Sequence[RetrievedChunk], budget: int) -> list[RetrievedChunk]:
    """Keep the highest-ranked whole chunks that fit a whitespace-token budget."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    chosen: list[RetrievedChunk] = []
    used = 0
    for item in chunks:
        size = len(tokenize(item.chunk.text))
        if used + size <= budget:
            chosen.append(item)
            used += size
    return chosen


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class DemoLLM:
    """Offline demo adapter: returns a relevant context sentence verbatim."""
    def generate(self, prompt: str) -> str:
        context = prompt.split("CONTEXT:\n", 1)[1].split("\n\nQUESTION:", 1)[0]
        question = prompt.split("\n\nQUESTION:\n", 1)[1].split("\n\nAnswer:", 1)[0]
        qterms = set(tokenize(question)) - STOP_WORDS
        sentences = re.split(r"(?<=[.!?])\s+", context)
        if not sentences:
            return "I don't have information on that."
        ranked = sorted(sentences, key=lambda s: sum(t in set(tokenize(s)) for t in qterms), reverse=True)
        return ranked[0].strip()


class RAGPipeline:
    def __init__(self, store: JsonVectorStore, llm: LLM, score_threshold: float = 0.12, context_budget: int = 180):
        self.store, self.llm = store, llm
        self.score_threshold, self.context_budget = score_threshold, context_budget
        self.last_llm_called = False

    def answer(self, question: str, k: int = 4) -> str:
        retrieved = self.store.retrieve(question, k)
        self.last_llm_called = False
        if not retrieved or retrieved[0].score < self.score_threshold:
            return "I don't have information on that."
        context_chunks = fit_context(retrieved, self.context_budget)
        if not context_chunks:
            return "I don't have information on that."
        context = "\n".join(item.chunk.text for item in context_chunks)
        prompt = (
            "Answer ONLY using the context. If the context does not contain the answer, "
            "say: I don't have information on that.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nAnswer:"
        )
        self.last_llm_called = True
        return self.llm.generate(prompt)


# Eight source documents, each with traceable metadata.
DOCUMENTS = [
    Document("employee_handbook.md", "Employees receive 12 casual leaves per year. Casual leave requests should be submitted to the manager before the leave begins.", {"category": "leave", "version": "2026"}),
    Document("employee_handbook.md", "Full-time employees receive 18 days of earned leave annually. Earned leave can be carried forward up to 30 days.", {"category": "leave", "version": "2026"}),
    Document("benefits.md", "The company observes 10 public holidays each calendar year. The holiday calendar is published in January.", {"category": "benefits", "version": "2026"}),
    Document("benefits.md", "Eligible employees may enroll in the group health insurance plan from their first day of employment.", {"category": "benefits", "version": "2026"}),
    Document("expense_policy.md", "Business travel expenses must be submitted within 30 days with itemized receipts.", {"category": "expenses", "version": "2026"}),
    Document("expense_policy.md", "Meals during approved business travel are reimbursed up to 1500 rupees per day.", {"category": "expenses", "version": "2026"}),
    Document("workplace.md", "The standard work week is Monday through Friday. Core collaboration hours are 10 AM to 4 PM local time.", {"category": "workplace", "version": "2026"}),
    Document("equipment.md", "New employees receive a company laptop and may request an external monitor from IT.", {"category": "equipment", "version": "2026"}),
]

ANSWERABLE = [
    ("How many casual leaves per year?", "12 casual leaves"),
    ("How many earned leave days annually?", "18 days"),
    ("How many public holidays each year?", "10 public holidays"),
    ("When should travel expenses be submitted?", "within 30 days"),
    ("How much are meals reimbursed per day during business travel?", "1500 rupees per day"),
    ("What are the core collaboration hours?", "10 AM to 4 PM"),
]
UNANSWERABLE = ["Who won the world cup?", "What is the office Wi-Fi password?", "How many pets are allowed in the office?", "What is the CEO's home address?"]


def run_demo(path: str | Path = "rag_index.json") -> None:
    store = JsonVectorStore(path)
    all_chunks = [chunk for document in DOCUMENTS for chunk in chunk_document(document)]
    inserted_first = store.upsert(all_chunks)
    count_after_first = len(store)
    inserted_second = store.upsert(all_chunks)
    print(f"Indexed {len(DOCUMENTS)} documents / {len(all_chunks)} chunks; first run added {inserted_first}, second run added {inserted_second}; total {len(store)} (was {count_after_first}).")

    pipeline = RAGPipeline(store, DemoLLM(), score_threshold=0.18)
    print("\nAnswerable questions:")
    for question, _expected in ANSWERABLE:
        print(f"Q: {question} -> {pipeline.answer(question)}")
    print("\nUnanswerable questions (LLM must not be called):")
    for question in UNANSWERABLE:
        answer = pipeline.answer(question)
        assert answer == "I don't have information on that." and not pipeline.last_llm_called
        print(f"Q: {question} -> {answer} [LLM called: {pipeline.last_llm_called}]")

    print("\nContext budget checks (top k = 2, 5, 10; budget = 45 tokens):")
    for k in (2, 5, 10):
        retrieved = store.retrieve("How many casual leaves per year?", k)
        fitted = fit_context(retrieved, 45)
        used = sum(len(tokenize(item.chunk.text)) for item in fitted)
        assert used <= 45
        print(f"k={k}: retrieved {len(retrieved)}, fit {len(fitted)} chunks / {used} tokens")


if __name__ == "__main__":
    run_demo()
