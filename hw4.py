"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from collections import Counter

from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi

_TABLE_PARSER = "html.parser"
_DOC_PARSER = "lxml"
_SECTION_SEP = " > "
_HEADER_CHARS = 150          # max characters of the metadata/section header line of a chunk


# --------------------------------------------------------------------------- small text helpers

def _ws(text: Any) -> str:
    """Collapse runs of whitespace, otherwise keep the text unchanged."""
    return re.sub(r"\s+", " ", str(text)).strip()


def _join(*parts: str) -> str:
    return _SECTION_SEP.join(p for p in parts if p)


def _int_attr(value: Any, default: int = 1) -> int:
    try:
        return max(1, int(str(value)))
    except (TypeError, ValueError):
        return default


def _grid_rows(rows) -> list[list[tuple[int, str]]]:
    """[(column index, text), ...] per row, expanding colspan / rowspan into a regular grid."""
    out: list[list[tuple[int, str]]] = []
    occupied: dict[int, int] = {}
    for row in rows:
        cells = row.find_all(["td", "th"], recursive=False)
        entries: list[tuple[int, str]] = []
        col = 0
        for cell in cells:
            while occupied.get(col, 0) > 0:
                col += 1
            text = _ws(cell.get_text(" "))
            colspan = _int_attr(cell.get("colspan"))
            rowspan = _int_attr(cell.get("rowspan"))
            for k in range(colspan):
                entries.append((col + k, text))
                if rowspan > 1:
                    occupied[col + k] = max(occupied.get(col + k, 0), rowspan - 1)
            col += colspan
        for c in list(occupied):
            if occupied[c] > 0:
                occupied[c] -= 1
                if occupied[c] == 0:
                    occupied.pop(c)
        out.append(entries)
    return out


# --------------------------------------------------------------------------- Task 1.1

def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, _TABLE_PARSER)
    table = soup.find("table")
    if table is None:                       # a fragment without <table>: fall back to its text
        return _ws(soup.get_text(" "))

    caption = _ws(table.caption.get_text(" ")) if table.caption is not None else ""

    header_rows = []
    thead = table.find("thead")
    if thead is not None:
        header_rows = thead.find_all("tr")
    else:
        first = table.find("tr")
        if first is not None:
            cells = first.find_all(["td", "th"], recursive=False)
            if cells and all(c.name == "th" for c in cells):
                header_rows = [first]

    headers: dict[int, str] = {}
    for row in _grid_rows(header_rows):
        for col, text in row:
            if text and col not in headers:
                headers[col] = text

    tbody = table.find("tbody")
    if tbody is not None:
        body_rows = tbody.find_all("tr")
    else:
        body_rows = [r for r in table.find_all("tr") if r not in header_rows]

    lines: list[str] = []
    if caption:
        lines.append(caption)

    for entries in _grid_rows(body_rows):
        if not entries:
            continue
        cols = [c for c, _ in entries]
        texts = [t for _, t in entries]
        # A row made of one cell spanning all columns is a section heading ("Assets", "Current
        # liabilities", "Operating activities"): keep it on its own line as context.
        if len(texts) > 1 and len(set(texts)) == 1 and len(set(cols)) == len(cols):
            if texts[0]:
                lines.append(texts[0] if texts[0].endswith(":") else texts[0] + ":")
            continue

        label = texts[0] if cols[0] == 0 else ""
        parts: list[str] = [label] if label else []
        for col, value in entries:
            if not value or (col == 0 and label):
                continue
            head = headers.get(col, "")
            parts.append(f"{head}: {value}" if head else value)

        line = " | ".join(parts)
        if not line:
            continue
        if len(line) <= MAX_LINE_CHARS:
            lines.append(line)
            continue
        # Too long for the grader: repeat the row label once per column instead.
        for col, value in entries:
            if not value or (col == 0 and label):
                continue
            head = headers.get(col, "")
            piece = " | ".join(p for p in (label, f"{head}: {value}" if head else value) if p)
            if piece:
                lines.append(piece)

    return "\n".join(lines)


# --------------------------------------------------------------------------- Task 1.2

# Filled in while chunk_document runs; parse_query then knows what the corpus contains.
_CORPUS_STATE: dict[str, Any] = {"companies": {}, "brokers": set(), "auditors": set()}


def _document_metadata(soup: BeautifulSoup, file_name: str, text: str) -> dict:
    """company / fiscal_year / doc_type of one document, read from its first lines (Appendix A.2)."""
    h1_tag = soup.find("h1")
    h1 = _ws(h1_tag.get_text(" ")) if h1_tag is not None else ""
    h2s = [_ws(h.get_text(" ")) for h in soup.find_all("h2")]
    broker_tag = soup.find("div", class_="broker")

    if broker_tag is not None or any(re.search(r"results review", h, re.I) for h in h2s):
        doc_type = "research_report"
    elif any(re.search(r"earnings conference call|earnings call", h, re.I) for h in h2s):
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"
    if doc_type == "research_report" and broker_tag is None and \
            not any(re.search(r"results review", h, re.I) for h in h2s):
        doc_type = "annual_report"

    company = re.sub(r"\([^()]*\)\s*$", "", h1).strip() or file_name

    year = None
    if doc_type == "annual_report":
        subtitle = ""
        sub_tag = soup.find("p", class_="subtitle")
        if sub_tag is not None:
            subtitle = _ws(sub_tag.get_text(" "))
        match = (re.search(r"(20\d{2})", subtitle)
                 or re.search(r"fiscal year ended[^.]{0,60}?(20\d{2})", text, re.I)
                 or re.search(r"(20\d{2})", text))
        year = int(match.group(1)) if match else 2025
    elif doc_type == "earnings_call":
        match = (re.search(r"(?:Full Year|Fiscal Year)\s*(20\d{2})", " ".join(h2s), re.I)
                 or re.search(r"(20\d{2})", " ".join(h2s)))
        year = int(match.group(1)) if match else 2025
    else:
        match = re.search(r"FY\s*(20\d{2})", " ".join(h2s) + " " + text[:2000], re.I)
        year = int(match.group(1)) if match else 2025

    _CORPUS_STATE["companies"][company_key(company)] = company
    if doc_type == "research_report" and broker_tag is not None:
        broker = _ws(broker_tag.get_text(" ")).split("|")[0].strip()
        if broker:
            _CORPUS_STATE["brokers"].add(broker)
    auditor = re.search(
        r"([A-Z][A-Za-z&.\-']*(?:\s+[A-Z][A-Za-z&.\-']*){1,3})\s+audited\b", text)
    if auditor:
        _CORPUS_STATE["auditors"].add(_ws(auditor.group(1)))

    return {"company": company, "fiscal_year": int(year), "doc_type": doc_type}


def _document_blocks(soup: BeautifulSoup) -> list[tuple[str, str, str]]:
    """(kind, section, text) for every heading / paragraph / list item / table, in reading order."""
    blocks: list[tuple[str, str, str]] = []
    body = soup.body or soup
    h2 = h3 = ""
    for el in body.find_all(["h1", "h2", "h3", "p", "li", "table"]):
        name = el.name
        if name == "table":
            blocks.append(("table", _join(h2, h3), table_to_text(str(el))))
            continue
        if name == "h1":
            text = _ws(el.get_text(" "))
            if text:
                blocks.append(("p", "", text))
            continue
        if name == "h2":
            h2, h3 = _ws(el.get_text(" ")), ""
            continue
        if name == "h3":
            h3 = _ws(el.get_text(" "))
            continue
        text = _ws(el.get_text(" "))
        if not text:
            continue
        if name == "li":
            if h2.strip().lower() == "contents":
                continue
            text = "• " + text
        blocks.append(("p", _join(h2, h3), text))
    return blocks


def _chunk_header(meta: dict, section: str) -> str:
    """One short line telling a reader (and the generator) what document and section this is."""
    label = f"{meta['company']} | {meta['doc_type'].replace('_', ' ')} | FY{meta['fiscal_year']}"
    if section:
        label += f" | {section}"
    return "[" + label[:_HEADER_CHARS] + "]"


def _split_long(text: str, limit: int) -> list[str]:
    """Split a too-long text at spaces into pieces of at most `limit` characters."""
    limit = max(limit, 80)
    pieces, rest = [], text
    while len(rest) > limit:
        cut = rest.rfind(" ", 0, limit)
        if cut <= limit // 2:
            cut = limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return pieces


def _table_pieces(text: str, limit: int) -> list[str]:
    """Split table text into chunks, repeating the caption (the unit) in every piece."""
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return []
    caption = ""
    if " | " not in lines[0] and not re.match(r"^\S+\s*:", lines[0]):
        caption, lines = lines[0], lines[1:]
    budget = max(100, limit - (len(caption) + 1 if caption else 0))
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        if len(line) > budget:
            if current:
                pieces.append("\n".join(current))
                current, current_len = [], 0
            pieces.extend(_split_long(line, budget))
            continue
        if current_len + len(line) + 1 > budget:
            pieces.append("\n".join(current))
            current, current_len = [], 0
        current.append(line)
        current_len += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    return [(caption + "\n" + piece) if caption else piece for piece in pieces]


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, _DOC_PARSER)
    for tag in soup.find_all(["script", "style", "nav", "head", "title"]):
        tag.decompose()

    meta = _document_metadata(soup, file_name, _ws(soup.get_text(" ")))
    blocks = _document_blocks(soup)

    chunks: list[Document] = []
    buffer: list[str] = []
    buffer_section = ""
    buffer_len = 0

    def chunk_metadata(section: str) -> dict:
        return {"source": file_name, "company": meta["company"],
                "fiscal_year": meta["fiscal_year"], "doc_type": meta["doc_type"],
                "section": section}

    def flush() -> None:
        nonlocal buffer, buffer_section, buffer_len
        if buffer:
            section = buffer_section
            body = "\n".join(buffer).strip()
            header = _chunk_header(meta, section)
            chunks.append(Document(page_content=header + "\n" + body,
                                   metadata=chunk_metadata(section)))
        buffer, buffer_section, buffer_len = [], "", 0

    for kind, section, text in blocks:
        text = text.strip()
        if not text:
            continue
        header = _chunk_header(meta, section)
        limit = max(200, MAX_CHUNK_CHARS - len(header) - 1)

        if kind == "table":
            flush()
            for piece in _table_pieces(text, limit):
                chunks.append(Document(page_content=header + "\n" + piece,
                                       metadata=chunk_metadata(section)))
            continue

        if buffer and (section != buffer_section or buffer_len + len(text) + 1 > limit):
            flush()
        if len(text) > limit:
            flush()
            for piece in _split_long(text, limit):
                chunks.append(Document(page_content=header + "\n" + piece,
                                       metadata=chunk_metadata(section)))
            continue
        if not buffer:
            buffer_section = section
        buffer.append(text)
        buffer_len += len(text) + 1

    flush()
    return chunks


# --------------------------------------------------------------------------- Task 2.2

# Words that are never part of a company name when we extract one from a question.
_ROLE_WORDS = {
    "chief", "financial", "executive", "officer", "cfo", "ceo", "coo", "cto",
    "director", "chair", "board", "general", "counsel", "president", "quarter",
    "fiscal", "results", "review", "auditor", "audit", "committee", "analyst",
    "research", "equity", "securities", "capital", "partners", "llp", "usd",
    "mr", "ms", "mrs", "dr", "prof", "the", "this", "its", "our", "which",
    "what", "who", "when", "where", "why", "on", "in", "at", "for", "of", "and",
    "or", "to", "did", "does", "do", "was", "were", "is", "are", "has", "have",
    "had", "than", "with", "by", "as", "from", "percent", "million", "millions",
    "billion", "share", "shares", "price", "target", "investment", "rating",
    "forecast", "estimate", "city",
}

_LEGAL_SUFFIX_TOKENS = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc"}


def _company_like(candidate: str) -> bool:
    words = [w.strip(".,;:'") for w in candidate.split()]
    if len(words) < 2:
        return False
    if any(re.search(r"\d", w) for w in words):
        return False
    low = [w.lower() for w in words]
    if all(w in _ROLE_WORDS for w in low):
        return False
    if any(w in _ROLE_WORDS and w not in _LEGAL_SUFFIX_TOKENS for w in low):
        return False
    return True


def _entity_keys() -> set[str]:
    """Normalised names of the brokers and auditors, which are never the company asked about."""
    keys = set()
    for name in list(_CORPUS_STATE["brokers"]) + list(_CORPUS_STATE["auditors"]):
        keys.add(company_key(name))
    return keys


def _find_companies(question: str) -> list[str]:
    """Every company the question asks about, as named in the question (brokers excluded)."""
    found: list[tuple[int, int, str, str]] = []      # (start, end, name, how it was found)

    def add(start: int, end: int, name: str, kind: str) -> None:
        name = re.sub(r"(?:'s|s')$", "", _ws(name)).strip()
        if not name:
            return
        if any(not (end <= s or start >= e) for s, e, _, _ in found):
            return
        found.append((start, end, name, kind))

    # 1. known companies of the corpus (longest alias first, so "Northgate Robotics" wins over a
    #    shorter prefix and "Northgate Robotic Systems" is not mistaken for "Northgate Robotics")
    aliases: dict[str, str] = {}
    for key, name in _CORPUS_STATE["companies"].items():
        aliases.setdefault(name.lower(), name)
        if key:
            aliases.setdefault(key, name)
    for alias, name in sorted(aliases.items(), key=lambda kv: len(kv[0]), reverse=True):
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?:'s|s')?(?![A-Za-z0-9])",
                             re.I)
        for match in pattern.finditer(question):
            add(match.start(), match.end(), match.group(0), "known")

    # 2. a new company sharing a brand with a known one: "Northgate Robotic Systems"
    brands = sorted({n.split()[0] for n in _CORPUS_STATE["companies"].values() if len(n.split()) > 1},
                    key=len, reverse=True)
    if brands:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])(" + "|".join(re.escape(b) for b in brands) +
            r")((?:\s+[A-Z][A-Za-z&.\-]*){1,3})")
        for match in pattern.finditer(question):
            add(match.start(), match.end(), match.group(0), "brand")

    # 3. the two sides of a comparison: "...: Northgate Robotics or Northgate Payments?"
    comparison = re.search(r":\s*([^:?]+?)\s+or\s+([^?]+?)\?", question)
    if comparison:
        for group in (comparison.group(1), comparison.group(2)):
            candidate = _ws(group).strip(" .,")
            if candidate:
                add(question.find(candidate), question.find(candidate) + len(candidate),
                    candidate, "comparison")

    # 4. possessive form: "Brightwater Software's revenue", "Lumen Harbor Foods' statements"
    pattern = re.compile(r"([A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*){0,3})(?:'s|')")
    for match in pattern.finditer(question):
        add(match.start(1), match.end(1), match.group(1), "possessive")

    # 5. only if nothing was found: any capitalised multi-word phrase that looks like a name
    if not found:
        pattern = re.compile(r"([A-Z][A-Za-z&.\-]*(?:\s+[A-Z][A-Za-z&.\-]*){1,3})")
        for match in pattern.finditer(question):
            add(match.start(1), match.end(1), match.group(1), "generic")

    rejected = _entity_keys()
    accepted: list[tuple[int, int, str]] = []
    for start, end, name, kind in found:
        key = company_key(name)
        if not key or key in rejected:
            continue
        if kind == "known":
            accepted.append((start, end, name))
            continue
        if kind == "brand":
            if len(name.split()) >= 2 and not re.search(r"\d", name):
                accepted.append((start, end, name))
            continue
        if _company_like(name):
            accepted.append((start, end, name))

    names: list[str] = []
    keys: set[str] = set()
    for _, _, name in sorted(accepted):
        key = company_key(name)
        if key in keys:
            continue
        keys.add(key)
        names.append(name)
    return names


def _find_year(question: str) -> int | None:
    match = re.search(r"FY\s*[-']?\s*(20\d{2})", question, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:31 December|December 31|31 Dec)\s+(20\d{2})", question, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(20\d{2})\b", question)
    return int(match.group(1)) if match else None


def _find_doc_type(question: str) -> str:
    if re.search(r"earnings call|conference call|fourth[- ]quarter|fourth quarter|\bq[1-4]\b",
                 question, re.I):
        return "earnings_call"
    if re.search(r"\brating\b|\bratings\b|target price|price target|forecast|estimat|"
                 r"results review|broker|analyst|equity research|outperform|overweight|coverage",
                 question, re.I):
        return "research_report"
    if re.search(r"guidance|guided|guide|share repurchase|buyback|repurchase programme",
                 question, re.I):
        return "earnings_call"
    return "annual_report"


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    return {"companies": _find_companies(question),
            "fiscal_year": _find_year(question),
            "doc_type": _find_doc_type(question)}


# --------------------------------------------------------------------------- Task 2: index

_STOPWORDS = set("""a an the and or but if then else of for to in on at by from with without into
over under about above below between during after before again further once here there when where
why how all any both each few more most other some such no nor not only own same so than too very
can could may might must shall should will would is are was were be been being have has had having
do does did doing done it its itself this that these those i me my we our you your he him his she
her they them their who whom whose which what as also per please approximately about around
usd million millions billion percent per cent year years fy q1 q2 q3 q4 hmm""".split())

# Words that are never evidence that a metric is disclosed: question words, generic finance words.
_GENERIC_TOKENS = set("""about after amount approximately around audited company company's current
during each end financial firm fiscal forecast generate generated guidance guide headquarter
headquartered headquarters hold held last million millions billion name named next percent
percentage period please report reported respectively result results review share shares spend
spent statement statements stock target total value what when where which who why year years
city prices price month months quarter quarters fourth first second third full half annual
increase decrease increased decreased growth grew higher highest lower lowest more most less
least same other another compare compared comparison option options company companies
much many large small big biggest announce announced announces announcement nearly roughly
approximately additional both either neither whether while during per respectively ever
""".split())

_SYNONYMS: dict[str, list[str]] = {
    "headcount": ["employees", "employee"],
    "staff": ["employees"],
    "employees": ["headcount", "staff"],
    "cash": ["equivalents"],
    "equivalents": ["cash"],
    "receivable": ["receivables", "trade"],
    "receivables": ["receivable"],
    "borrowing": ["borrowings", "debt"],
    "borrowings": ["borrowing", "debt"],
    "debt": ["borrowings", "borrowing"],
    "inventory": ["inventories"],
    "inventories": ["inventory"],
    "revenue": ["sales", "turnover"],
    "sales": ["revenue"],
    "profit": ["income", "earnings"],
    "income": ["profit", "earnings"],
    "earnings": ["income", "profit"],
    "assets": ["asset"],
    "equity": ["equity"],
    "auditor": ["audit"],
    "audit": ["auditor"],
    "repurchase": ["buyback"],
    "buyback": ["repurchase"],
    "cfo": ["chief", "financial", "officer"],
    "ceo": ["chief", "executive", "officer"],
    "headquartered": ["headquarters"],
    "headquarters": ["headquartered"],
    "target": ["price"],
    "rating": ["recommendation"],
    "turnover": ["revenue", "sales"],
    "personnel": ["employee"],
    "workforce": ["employee"],
    "fte": ["employee"],
    "capex": ["property", "plant", "equipment"],
    "gearing": ["borrowings"],
    "indebtedness": ["borrowings"],
    "remuneration": ["compensation", "salary"],
    "payout": ["dividend"],
}


def _stem(token: str) -> str:
    """A tiny, consistent suffix stripper so that "borrowing" and "borrowings" meet."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 5:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        token = token[:-1]
    if token.endswith("ing") and len(token) > 6:
        token = token[:-3]
    elif token.endswith("ed") and len(token) > 5:
        token = token[:-2]
    return token


def _tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("\u2019", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)          # 2,710.4 -> 2710.4
    text = re.sub(r"\bfy\s*'?(\d{4})\b", r"\1", text)      # FY2025 -> 2025
    raw = re.findall(r"[a-z0-9][a-z0-9%.\-]*", text)
    tokens: list[str] = []
    for token in raw:
        token = token.strip(".-")
        if not token or token in _STOPWORDS:
            continue
        if re.fullmatch(r"\d{1,2}", token):                # keep years, drop small numbers
            continue
        tokens.append(_stem(token))
    return tokens or ["_empty_"]


def _query_tokens(question: str, companies: list[str]) -> list[str]:
    """BM25 query: the question without the company names, plus a few synonyms."""
    text = question
    for name in companies:
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?:'s|s')?", " ", text, flags=re.I)
    base = _tokenize(text)
    tokens = list(base)
    for token in base:
        for synonym in _SYNONYMS.get(token, []):
            tokens.extend(_tokenize(synonym))
    seen: set[str] = set()
    out: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out or ["_empty_"]


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    chunks = list(chunks)
    tokens = [_tokenize(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokens, k1=1.2, b=0.7)
    df: Counter = Counter()
    for token_list in tokens:
        df.update(set(token_list))
    company_keys = {company_key((c.metadata or {}).get("company", "")) for c in chunks}
    return {"chunks": chunks, "tokens": tokens, "bm25": bm25, "df": df,
            "vocab": set(df), "company_keys": company_keys}


# --------------------------------------------------------------------------- Tasks 2 and 3

def _preferred_doc_year(year: int, doc_type: str) -> int:
    """The document year whose table columns contain the named fiscal year."""
    if doc_type == "annual_report":
        if year <= 2024:
            return year            # the FY2024 report shows 2024 and 2023
        return 2025                # the FY2025 report shows 2025 and 2024
    return 2025                    # calls and research reports review FY2025


def _answerable(index: dict, question: str, parsed: dict) -> bool:
    """False when the question asks for something the corpus never mentions at all."""
    text = question
    for name in list(parsed.get("companies") or []) + list(_CORPUS_STATE["brokers"]) + \
            list(_CORPUS_STATE["auditors"]):
        text = re.sub(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?:'s|s')?", " ", text, flags=re.I)
    tokens = _tokenize(text)
    vocab = index["vocab"]
    for token in tokens:
        if token in _GENERIC_TOKENS or token in _STOPWORDS:
            continue
        if len(token) < 4 or re.fullmatch(r"[\d.,%]+", token):
            continue
        if token in vocab:
            continue
        if any(_stem(s) in vocab for s in _SYNONYMS.get(token, [])):
            continue
        return False
    return True


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not isinstance(index, dict) or not index.get("chunks"):
        return []

    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    year = parsed.get("fiscal_year")
    doc_type = parsed.get("doc_type")

    matched_keys: list[str] = []
    unknown_company = False
    for name in companies:
        key = company_key(name)
        if key in index["company_keys"]:
            if key not in matched_keys:
                matched_keys.append(key)
        else:
            unknown_company = True
    # A question about a company that is not in the corpus, or a comparison where one of the two
    # companies is missing, cannot be answered: abstain.
    if companies and (unknown_company or not matched_keys):
        return []
    # Years the library does not cover: abstain. Annual reports show FY2023-FY2025, earnings calls
    # review FY2025 and guide FY2026, research reports carry FY2024A-FY2027E estimates.
    if isinstance(year, int):
        low, high = {"annual_report": (2023, 2025),
                     "earnings_call": (2024, 2026),
                     "research_report": (2024, 2027)}.get(doc_type, (2023, 2027))
        if not (low <= year <= high):
            return []

    chunks = index["chunks"]
    q_tokens = _query_tokens(question, companies)
    scores = index["bm25"].get_scores(q_tokens)

    candidates: list[int] = []
    for i, chunk in enumerate(chunks):
        meta = chunk.metadata or {}
        if matched_keys and company_key(meta.get("company", "")) not in matched_keys:
            continue
        if doc_type == "research_report" and meta.get("doc_type") != "research_report":
            continue
        if isinstance(year, int):
            doc_year = meta.get("fiscal_year")
            if isinstance(doc_year, int) and not (year - 2 <= doc_year <= year + 1):
                continue
        candidates.append(i)

    adjusted: dict[int, float] = {}
    for i in candidates:
        meta = chunks[i].metadata or {}
        score = float(scores[i])
        if doc_type and meta.get("doc_type") == doc_type:
            score += 0.6
        if doc_type == "earnings_call" and meta.get("doc_type") != "earnings_call":
            score -= 0.4
        if isinstance(year, int):
            doc_year = meta.get("fiscal_year")
            if isinstance(doc_year, int):
                if doc_year == _preferred_doc_year(year, meta.get("doc_type", "")):
                    score += 2.5
                elif abs(doc_year - year) <= 1:
                    score += 0.3
        adjusted[i] = score

    ranked = sorted(candidates, key=lambda i: adjusted[i], reverse=True)

    if len(matched_keys) >= 2:
        # A comparison needs evidence for every company: pick the best chunks per company.
        picked: list[int] = []
        per_company = max(2, MAX_RETRIEVED // len(matched_keys))
        for key in matched_keys:
            group = [i for i in ranked
                     if company_key(chunks[i].metadata.get("company", "")) == key]
            picked.extend(group[:per_company])
        for i in ranked:
            if len(picked) >= MAX_RETRIEVED:
                break
            if i not in picked:
                picked.append(i)
    else:
        picked = ranked[:MAX_RETRIEVED]

    chosen = [chunks[i] for i in picked[:MAX_RETRIEVED]]
    if not chosen:
        return []
    if not _answerable(index, question, parsed):
        return []
    return chosen


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
