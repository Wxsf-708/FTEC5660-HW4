"""Task 5: ablation study for Homework 4.

Runs the same public_test set through seven configurations. B0 is the naive RAG baseline of
Tutorial 7 section 2; every later variant changes exactly one component relative to the row above
it. The last row, V6, is the submitted hw4.py.

    python3 ablation.py --data-folder public_test --output ablation_results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4

CONFIGS = [
    ("B0", dict(chunker="naive", parse=False, tokenizer="naive", header=False,
                comparisons=False, abstain=False)),
    ("V1", dict(chunker="table", parse=False, tokenizer="naive", header=False,
                comparisons=False, abstain=False)),
    ("V2", dict(chunker="table", parse=True, tokenizer="naive", header=False,
                comparisons=False, abstain=False)),
    ("V3", dict(chunker="table", parse=True, tokenizer="domain", header=False,
                comparisons=False, abstain=False)),
    ("V4", dict(chunker="table", parse=True, tokenizer="domain", header=True,
                comparisons=False, abstain=False)),
    ("V5", dict(chunker="table", parse=True, tokenizer="domain", header=True,
                comparisons=True, abstain=False)),
    ("V6", dict(chunker="table", parse=True, tokenizer="domain", header=True,
                comparisons=True, abstain=True)),
]

LABELS = {
    "B0": "naive baseline (get_text, RecursiveCharacterTextSplitter, BM25 top-5, no parsing, never abstain)",
    "V1": "+ table_to_text and structure-aware chunking",
    "V2": "+ metadata filtering from parse_query",
    "V3": "+ domain tokeniser (stemming, number / FY normalisation, synonyms)",
    "V4": "+ contextual chunk headers",
    "V5": "+ per-company retrieval for comparison questions",
    "V6": "+ abstention (unknown company, out-of-range year, metric absent) = submitted code",
}


# --------------------------------------------------------------------------- chunking

def build_chunks(cfg: dict, corpus: dict[str, str]) -> dict[str, list]:
    chunks_by_file: dict[str, list] = {}
    for file_name, html in corpus.items():
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(["script", "style", "nav", "head", "title"]):
            tag.decompose()
        meta = hw4._document_metadata(soup, file_name, hw4._ws(soup.get_text(" ")))

        if cfg["chunker"] == "naive":
            text = soup.get_text("\n")
            splitter = RecursiveCharacterTextSplitter(chunk_size=hw4.MAX_CHUNK_CHARS,
                                                      chunk_overlap=0)
            chunks = splitter.create_documents(
                [text],
                metadatas=[{"source": file_name, "company": meta["company"],
                            "fiscal_year": meta["fiscal_year"], "doc_type": meta["doc_type"]}],
            )
            chunks_by_file[file_name] = chunks
            continue

        chunks = hw4.chunk_document(file_name, html)
        if not cfg["header"]:
            for chunk in chunks:                      # drop the contextual header line only
                body = chunk.page_content.split("\n", 1)
                if len(body) > 1 and body[0].startswith("["):
                    chunk.page_content = body[1]
        chunks_by_file[file_name] = chunks
    return chunks_by_file


def naive_tokens(text: str) -> list[str]:
    return text.lower().split() or ["_empty_"]


def build_variant_index(cfg: dict, chunks: list):
    if cfg["tokenizer"] == "domain" and cfg["chunker"] == "table":
        return hw4.build_index(chunks)
    tokens = [naive_tokens(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokens, k1=1.5, b=0.75)
    df: Counter = Counter()
    for token_list in tokens:
        df.update(set(token_list))
    return {"chunks": chunks, "bm25": bm25, "vocab": set(df), "df": df,
            "company_keys": {hw4.company_key((c.metadata or {}).get("company", "")) for c in chunks}}


# --------------------------------------------------------------------------- retrieval

def retrieve_variant(index: dict, question: str, cfg: dict) -> list:
    parsed = hw4.parse_query(question) if cfg["parse"] else {"companies": [], "fiscal_year": None,
                                                             "doc_type": None}
    companies = parsed["companies"]
    year = parsed["fiscal_year"]
    doc_type = parsed["doc_type"]

    matched_keys: list[str] = []
    unknown = False
    for name in companies:
        key = hw4.company_key(name)
        if key in index["company_keys"]:
            if key not in matched_keys:
                matched_keys.append(key)
        else:
            unknown = True

    if cfg["abstain"] and companies and (unknown or not matched_keys):
        return []
    if cfg["abstain"] and isinstance(year, int):
        low, high = {"annual_report": (2023, 2025),
                     "earnings_call": (2024, 2026),
                     "research_report": (2024, 2027)}.get(doc_type, (2023, 2027))
        if not (low <= year <= high):
            return []

    chunks = index["chunks"]
    if cfg["tokenizer"] == "domain":
        q_tokens = hw4._query_tokens(question, companies)
    else:
        q_tokens = naive_tokens(question)
    scores = index["bm25"].get_scores(q_tokens)

    candidates: list[int] = []
    for i, chunk in enumerate(chunks):
        meta = chunk.metadata or {}
        if matched_keys and hw4.company_key(meta.get("company", "")) not in matched_keys:
            continue
        if cfg["parse"] and doc_type == "research_report" and meta.get("doc_type") != "research_report":
            continue
        if cfg["parse"] and isinstance(year, int):
            doc_year = meta.get("fiscal_year")
            if isinstance(doc_year, int) and not (year - 2 <= doc_year <= year + 1):
                continue
        candidates.append(i)

    adjusted: dict[int, float] = {}
    for i in candidates:
        meta = chunks[i].metadata or {}
        score = float(scores[i])
        if cfg["parse"]:
            if doc_type and meta.get("doc_type") == doc_type:
                score += 0.6
            if doc_type == "earnings_call" and meta.get("doc_type") != "earnings_call":
                score -= 0.4
            if isinstance(year, int) and isinstance(meta.get("fiscal_year"), int):
                if meta["fiscal_year"] == hw4._preferred_doc_year(year, meta.get("doc_type", "")):
                    score += 2.5
                elif abs(meta["fiscal_year"] - year) <= 1:
                    score += 0.3
        adjusted[i] = score

    ranked = sorted(candidates, key=lambda i: adjusted[i], reverse=True)

    if cfg["comparisons"] and len(matched_keys) >= 2:
        picked: list[int] = []
        per_company = max(2, hw4.MAX_RETRIEVED // len(matched_keys))
        for key in matched_keys:
            group = [i for i in ranked
                     if hw4.company_key(chunks[i].metadata.get("company", "")) == key]
            picked.extend(group[:per_company])
        for i in ranked:
            if len(picked) >= hw4.MAX_RETRIEVED:
                break
            if i not in picked:
                picked.append(i)
    else:
        picked = ranked[:hw4.MAX_RETRIEVED]

    chosen = [chunks[i] for i in picked[:hw4.MAX_RETRIEVED]]
    if cfg["abstain"] and chosen and not hw4._answerable(index, question, parsed):
        return []
    return chosen


# --------------------------------------------------------------------------- evaluation

def evaluate(name: str, cfg: dict, corpus, questions, ground_truth, docs_meta,
             repeats: int = 2) -> dict:
    chunks_by_file = build_chunks(cfg, corpus)
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]]
    index = build_variant_index(cfg, all_chunks)

    parsed = {qid: (hw4.parse_query(q) if cfg["parse"] else {}) for qid, q in questions.items()}
    retrieved = {qid: retrieve_variant(index, q, cfg) for qid, q in questions.items()}

    def answer(qid: str) -> str:
        try:
            return hw4.generate(questions[qid], retrieved[qid])
        except Exception:
            return ""

    accuracy_runs = []
    for _ in range(max(1, repeats)):
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(questions, pool.map(answer, questions)))
        accuracy_runs.append(
            sum(hw4.answer_correct(answers[q], ground_truth[q]) for q in questions) / len(questions))

    answerable = [q for q in questions if ground_truth[q]["evidence"]]
    unanswerable = [q for q in questions if not ground_truth[q]["evidence"]]
    parse_mean = sum(hw4.parse_score(parsed[q], ground_truth[q]) for q in questions) / len(questions)
    recall = sum(hw4.retrieval_hit(retrieved[q], ground_truth[q]) for q in answerable) / len(answerable)
    kept = sum(bool(retrieved[q]) for q in answerable) / len(answerable)
    rejected = sum(not retrieved[q] for q in unanswerable) / len(unanswerable)
    accuracy = sum(accuracy_runs) / len(accuracy_runs)

    # Tasks 2, 3 and 4: the retrieval-side points the ablation actually varies (60 in total).
    points_2_4 = 5.0 * kept
    points_2_4 += 10.0 * parse_mean
    points_2_4 += 15.0 * hw4.clip((recall - hw4.RECALL_ZERO) / (hw4.RECALL_FULL - hw4.RECALL_ZERO))
    points_2_4 += 10.0 * hw4.clip(kept + rejected - 1)
    points_2_4 += 20.0 * accuracy
    points_2_4 = round(points_2_4, 2)
    # Task 1.1 and 1.2 are perfect in every table variant, so their 15 points are held constant.
    points_1_4 = round(points_2_4 + 15.0, 2)

    return {"variant": name, "change": LABELS[name], "parse": round(parse_mean, 4),
            "recall@5": round(recall, 4), "kept": round(kept, 4),
            "rejected": round(rejected, 4), "accuracy": round(accuracy, 4),
            "points_2_4": points_2_4, "points_1_4": points_1_4,
            "chunks": len(all_chunks)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--output", default="ablation_results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    ground_truth = hw4.load_json(folder / "ground_truth.json")
    docs_meta = hw4.load_json(folder / "docs.json")

    rows = []
    for name, cfg in CONFIGS:
        row = evaluate(name, cfg, corpus, questions, ground_truth, docs_meta)
        rows.append(row)
        print(f"{name:>3}  parse {row['parse']:.3f}  recall {row['recall@5']:.3f}  "
              f"kept {row['kept']:.3f}  rejected {row['rejected']:.3f}  "
              f"accuracy {row['accuracy']:.3f}  points {row['points_1_4']:.2f}")

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
