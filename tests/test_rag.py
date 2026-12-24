"""Tests for chunking, citations, the refusal gate and the evaluation metrics. No API key or network needed."""
import json
from io import BytesIO
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from pypdf import PdfWriter

import evaluate
from rag.chain import NOT_FOUND, answer_question, parse_citations
from rag.embeddings import build_vectorstore
from rag.evaluation import facts_present, retrieval_metrics, score_answer, threshold_sweep
from rag.loader import chunk_document, load_and_chunk, read_pages, strip_edges

POLICY = Path("data/policies/IS-01_Information_Security_Policy.pdf")


# ─── Loading and chunking ──────────────────────────────────────────────────────

def test_sections_carry_over_page_breaks():
    pages = ["Policy\n1. Scope\nApplies to everyone.\n2. Passwords\nAt least 14 characters.",
             "MFA is required for VPN.\n3. Backup\nDaily backups."]
    chunks = chunk_document("Test Policy", pages, "test.pdf")
    by_text = {c.page_content.split("\n", 1)[1]: c.metadata for c in chunks if "\n" in c.page_content}
    assert by_text["MFA is required for VPN."] == {"source": "test.pdf", "title": "Test Policy", "page": 2,
                                                  "section": "2. Passwords", "chunk_id": "test.pdf#3"}
    assert by_text["Daily backups."]["section"] == "3. Backup"
    # The heading is repeated in the chunk text, so the chunk is retrievable by topic
    assert any(c.page_content.startswith("Test Policy - 2. Passwords\nAt least 14") for c in chunks)


def test_repeated_footer_and_page_numbers_are_removed():
    title, pages = read_pages(POLICY, POLICY.name)
    assert title == "Information Security Policy"
    assert not any("Internal" in line or line.startswith("Page ") for p in pages for line in p.splitlines())


def test_numbers_and_repeated_lines_inside_a_page_are_kept():
    lines = ["ACME Internal", "Years to keep", "Invoices", "8", "Lock your screen.", "Ledgers", "10", "ACME Internal", "Page 2 of 3"]
    repeated = {"ACME Internal", "Lock your screen."}
    assert strip_edges(lines, repeated, page_number=2) == lines[1:-2]
    assert strip_edges(["Ledgers", "10"], set(), page_number=1) == ["Ledgers", "10"]
    assert strip_edges(["Ledgers", "10", "4"], set(), page_number=4) == ["Ledgers", "10"]


def test_headings_with_umlauts_but_not_numbered_steps():
    pages = ["4. Übergangsregelung\nGilt bis Ende 2027.\n5. Lost laptops\nDo this:\n1. Call the help desk.\n2. Change your password."]
    chunks = chunk_document("Regeln", pages, "r.pdf")
    assert [c.metadata["section"] for c in chunks] == ["4. Übergangsregelung", "5. Lost laptops"]
    assert "2. Change your password." in chunks[1].page_content


def test_unreadable_and_scanned_pdfs_give_a_clear_error():
    with pytest.raises(ValueError, match="broken.pdf cannot be read"):
        load_and_chunk(BytesIO(b"not a pdf"), name="broken.pdf")
    scan, writer = BytesIO(), PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(scan)
    scan.seek(0)
    with pytest.raises(ValueError, match="scan.pdf contains no text"):
        load_and_chunk(scan, name="scan.pdf")


def test_fixed_chunks_record_every_section_they_overlap():
    chunks = load_and_chunk(POLICY, by_section=False)
    assert any("|" in c.metadata["sections_covered"] for c in chunks)


def test_new_upload_does_not_mix_with_previous_index():
    embeddings = DeterministicFakeEmbedding(size=32)
    first = build_vectorstore([Document(page_content="old policy", metadata={"source": "a"})], embeddings)
    second = build_vectorstore([Document(page_content="new policy", metadata={"source": "b"})], embeddings)
    assert first._collection.count() == 1 and second._collection.count() == 1


# ─── Citations and refusal ─────────────────────────────────────────────────────

def test_parse_citations_keeps_valid_numbers_in_order():
    assert parse_citations("Use MFA [2]. Also [2][5] and [1, 3].", n_sources=3) == [2, 1, 3]
    assert parse_citations("No sources here.", n_sources=3) == []
    assert parse_citations("Within 72 hours【1】 and 24 hours【2†L4-L6】.", n_sources=3) == [1, 2]


def doc(section, text="..."):
    return Document(page_content=f"Policy - {section}\n{text}",
                    metadata={"source": "IS-01.pdf", "title": "Policy", "page": 1, "section": section})


class StubStore:
    def __init__(self, hits):
        self.hits = hits

    def similarity_search_with_relevance_scores(self, question, k):
        return self.hits[:k]


class StubLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def invoke(self, messages):
        self.calls += 1
        return type("Reply", (), {"content": self.reply})()


def test_low_relevance_is_refused_without_calling_the_llm():
    llm = StubLLM("anything")
    result = answer_question("Vacation days?", StubStore([(doc("1. Scope"), 0.2)]), llm, min_relevance=0.35)
    assert result["status"] == "refused" and llm.calls == 0 and "0.20" in result["reason"]


@pytest.mark.parametrize("reply", [NOT_FOUND, f"**{NOT_FOUND}**", f"`{NOT_FOUND}`", f"The sources do not say this: {NOT_FOUND}"])
def test_not_found_from_the_llm_is_a_refusal(reply):
    result = answer_question("Guest Wi-Fi encryption?", StubStore([(doc("7. Network"), 0.5)]), StubLLM(reply))
    assert result["status"] == "refused" and result["citations"] == []


def test_cited_answer_returns_the_cited_sources():
    store = StubStore([(doc("4. Passwords", "At least 14 characters."), 0.7), (doc("5. Endpoint"), 0.5)])
    result = answer_question("Password length?", store, StubLLM("At least 14 characters [1]."))
    assert result["status"] == "answered"
    assert [(c["section"], c["excerpt"]) for c in result["citations"]] == [("4. Passwords", "At least 14 characters.")]


def test_answer_without_citation_is_flagged():
    result = answer_question("Password length?", StubStore([(doc("4. Passwords"), 0.7)]), StubLLM("14 characters."))
    assert result["status"] == "uncited" and result["reason"]


# ─── Evaluation metrics ────────────────────────────────────────────────────────

ITEMS = [{"id": "Q1", "source": "IS-01", "section": "4", "must_include": [["14"]]},
         {"id": "N1", "source": None}]


def test_retrieval_metrics_and_citation_label():
    spanning = Document(page_content="", metadata={"source": "IS-01.pdf", "section": "3. Access",
                                                   "sections_covered": "3. Access | 4. Passwords"})
    metrics = retrieval_metrics(ITEMS, [[(spanning, 0.6)], []])
    assert metrics["hit_at_1"] == 1.0                 # the chunk contains section 4...
    assert metrics["citation_label_at_1"] == 0.0      # ...but its citation would say section 3


def test_threshold_sweep():
    sweep = threshold_sweep(ITEMS, [0.5, 0.3], [0.25, 0.4])
    assert sweep == [{"threshold": 0.25, "answerable_passed": 1.0, "unanswerable_refused": 0.0},
                     {"threshold": 0.4, "answerable_passed": 1.0, "unanswerable_refused": 1.0}]


@pytest.mark.parametrize("answer, expected", [
    ("At least 14 characters.", True), ("At least 14 characters.", True), ("At least twelve characters.", False)])
def test_facts_present(answer, expected):
    assert facts_present(answer, [["14", "fourteen"]]) is expected


def test_score_answer():
    cited = {"source": "IS-01.pdf", "section": "4. Passwords"}
    good = score_answer(ITEMS[0], {"status": "answered", "answer": "14 characters [1]", "citations": [cited]})
    assert good["correct"] and good["cited_expected"]
    refused = score_answer(ITEMS[1], {"status": "refused", "answer": "", "citations": []})
    assert refused["correct"]


def test_a_run_without_llm_keeps_the_saved_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "RESULTS", tmp_path)
    items = [{"question": "Password length?"}]
    assert evaluate.saved_answers(items) == {}
    saved = {"end_to_end": {"model": "m"}, "details": [{"question": "Password length?"}]}
    (tmp_path / "eval_results.json").write_text(json.dumps({"top_k": 4, **saved}), encoding="utf-8")
    assert evaluate.saved_answers(items) == saved
    assert evaluate.saved_answers([{"question": "Something new?"}]) == {}  # they belong to other questions
