# SEEM5660 / FTEC5660 — Homework 4: Retrieval for an Equity-Research Assistant

A retrieval layer for a fixed answer generator over 40 synthetic annual reports, earnings-call
transcripts and broker reports. The only file edited is `hw4.py`, and only inside the
`# Your code` sections; the provided code (runner, generator, scorer) is untouched.

Public test score: **75.00 / 75** (about 6 s, 865 chunks, 46 generator calls, USD 0.0102).

---

## 1. Homework 4 solution

### 1.1 Pipeline

```mermaid
flowchart TD
    A["corpus/*.html<br/>40 documents"] --> T["table_to_text<br/>one line per row<br/>label + column: value"]
    A --> C["chunk_document<br/>structure-aware blocks<br/>+ metadata"]
    T --> C
    C --> D[("865 chunks<br/>company / fiscal_year / doc_type / section")]
    Q["question"] --> P["parse_query<br/>companies / fiscal_year / doc_type"]
    D --> I["build_index<br/>domain tokens + BM25Okapi"]
    P --> R["retrieve"]
    I --> R
    R -->|"unknown company, uncovered year,<br/>metric absent from corpus"| N["[] → NOT_FOUND"]
    R -->|"≤ 5 chunks, best first"| G["fixed generator"]
```

Two things decide the score, and they are separate problems. First, the passage that literally
contains the printed number has to be inside the five returned chunks. Second, the generator has to
see a passage whose company, document and fiscal year match the question, because it is a
general-purpose model with no idea which company the question is about. The pipeline therefore
spends most of its effort on *metadata* — derived once at chunking time, reused for filtering and
scoring at query time — rather than on ranking alone.

### 1.2 `table_to_text` (Task 1.1)

The tables are the hard part of the corpus: 220 tables, 40 of them with `colspan`/`rowspan`, no
multi-row headers, and section rows such as `<tr class="section"><th colspan="3">Assets</th></tr>`.

- `_grid_rows` expands every cell into a regular `(column_index, text)` grid using the HTML table
  model, so a value under a merged header still knows its column.
- The caption is emitted first, because it carries the unit ("USD millions") that the generator
  needs to answer with a bare number.
- Header cells are collected per column index from `<thead>`, or from a first row made entirely of
  `<th>` when there is no `<thead>`.
- Each body row becomes `Label | 2025: 2,710.4 | 2024: 2,629.1`, i.e. every value keeps both its
  row label and its column header.
- A row of one cell spanning the table is a section heading ("Assets", "Current liabilities"); it is
  kept on its own line so the rows below it retain their accounting context.
- Any line longer than 400 characters is re-emitted as one line per value, repeating the row label,
  so the grader's `MAX_LINE_CHARS` is never the thing that loses a number.
- Cell text is copied unchanged (no re-formatting of numbers), which is what the cell-level
  comparison checks.

### 1.3 `chunk_document` (Task 1.2)

- Metadata is read from the first lines of each document, exactly as Appendix A.2 describes:
  `<h1>` plus `<p class="subtitle">` for annual reports, `<h1>` "Company (EXCH: TICKER)" plus an
  `<h2>` mentioning "Earnings Conference Call" for transcripts, and the `<div class="broker">` line
  plus `<h2>` "FY2025 results review" for broker reports. The parser also records every company
  name, broker and auditor it meets into `_CORPUS_STATE`, which `parse_query` later uses as its
  vocabulary of known entities.
- `_document_blocks` walks the document in order and emits headings, paragraphs, list items and
  tables, maintaining a section path (`6. Financial statements > Consolidated income statement`)
  while skipping the table of contents.
- A table is never merged with prose: it becomes its own chunk (split by rows only if it exceeds
  1500 characters, with the caption repeated on every piece). A table that is cut in half is still
  readable, whereas a table buried in a paragraph is not.
- Narrative blocks are packed up to `MAX_CHUNK_CHARS = 1500`, never crossing a section boundary.
- Every chunk starts with a one-line header
  `[Northgate Robotics Inc. | annual report | FY2025 | 6. Financial statements > ...]`. This is the
  component that makes a table chunk self-describing: without it, a table of numbers contains no
  company name at all.

Result: 40/40 documents pass, 865 chunks, longest 1 498 characters.

### 1.4 `parse_query` (Task 2.2)

- **Companies.** Four complementary rules, in priority order: (i) longest known alias from the
  corpus vocabulary; (ii) brand-prefix expansion — the first word of a known company plus 1–3
  capitalised words — which catches companies that are *not* in the corpus (the unanswerable
  questions); (iii) the two sides of a colon in a comparison ("... FY2024: A or B?"); (iv) the
  possessive form ("Northgate Robotics'"). Candidates are then filtered against a small set of
  broker/auditor names and role words ("Chief Executive Officer", "Board") so that a person's title
  is not mistaken for a company.
- **Year.** `FY2025` → 2025, `31 December 2025` → 2025, then any bare `20xx`.
- **Document type.** "earnings call / conference call / Q4" → `earnings_call`; "rating, target
  price, forecast, estimate, results review" → `research_report`; "guidance, repurchase" →
  `earnings_call`; otherwise `annual_report`. Word boundaries matter: "operating income" contains
  the substring "rating", which cost me seven misclassified questions before I changed the pattern
  to `\brating\b`.

Public test: 60/60 questions with all three fields correct.

### 1.5 `build_index` and the domain tokeniser (Task 2.1)

BM25Okapi with `k1=1.2, b=0.7` over a domain-specific tokeniser:

- NFKC normalisation, thousands separators removed (`2,710.4` → `2710.4`);
- `FY2025` → `2025`, so a question's year and a column header's year meet;
- stop-word removal and dropping numeric tokens shorter than two characters;
- a light stemmer applied plurals-first (`borrowings` → `borrowing` → `borrow`, `employees` →
  `employee`), which fixed 11 questions where "borrowing" in the question did not match
  "borrowings" in the table;
- a synonym map for the ways the corpus words things differently from the questions
  (`headcount`/`employees`, `sales`/`revenue`, `profit`/`income`, `capex`/`capital expenditure`).

Query tokens are built from the *question minus the company names*, so a company that appears five
times in a narrative paragraph does not outvote the metric word.

### 1.6 `retrieve` and abstention (Tasks 2.3 and 3)

1. **Hard filters.** Keep only chunks of the companies named in the question. For research-report
   questions, keep only research reports. For a fiscal year, keep documents within `year-2 … year+1`;
   annual reports show FY2023–FY2025, transcripts FY2024–FY2026, broker notes FY2024A–FY2027E.
2. **Score adjustments.** +0.6 for the requested document type, −0.4 for non-transcripts on
   earnings-call questions, +2.5 when the document is the one where that year is the *current*
   column (`_preferred_doc_year`), +0.3 for an adjacent year.
3. **Comparisons.** When two or more companies are named, take the best two chunks per company and
   then top up to five, so one company cannot occupy all five slots.
4. **Abstention.** Return `[]` when the company is not in the corpus (or one side of a comparison
   is missing), when the year is outside the covered range, or when a content word of the question
   never occurs anywhere in the corpus (`_answerable` checks the question's content words against
   the global vocabulary, after the same stemming). That last rule is what rejects "lobbying
   spend", "carbon offset" and "churn": the words themselves are absent from this synthetic corpus,
   so no amount of ranking can find evidence for them.

---

## 2. Ablation (Task 5)

`ablation.py` rebuilds the index for each variant, evaluates all 60 questions, and averages answer
accuracy over two generator runs to damp the temperature-related noise. The table reports the
retrieval-side points (Tasks 2–4, 60 in total), i.e. the column `points_2_4` of
`ablation_results.csv`. The 15 points of Tasks 1.1–1.2 are held constant, because from V1 onwards
every variant reuses the submitted chunker; for B0 that 15 is the formula's constant, not a measured
score, since the naive splitter has no `table_to_text` at all. `ablation_results.csv` also carries
`points_1_4 = points_2_4 + 15`, the same score on the 75-point scale of the runner.

| Variant | Change | Parse | Recall@5 | Kept | Rejected | Answer acc. | Tasks 2–4 (`points_2_4`, of 60) | Chunks |
|---|---|---|---|---|---|---|---|---|
| B0 | `get_text` + `RecursiveCharacterTextSplitter(1500)`, whitespace tokens, no parsing, never abstain | 0.000 | 0.348 | 1.000 | 0.000 | 0.458 | 14.17 | 228 |
| V1 | + `table_to_text` and structure-aware chunking | 0.000 | 0.239 | 1.000 | 0.000 | 0.400 | 13.00 | 865 |
| V2 | + metadata filtering from `parse_query` | 1.000 | 0.674 | 1.000 | 0.357 | 0.750 | 40.09 | 865 |
| V3 | + domain tokeniser (stemming, number/FY normalisation, synonyms) | 1.000 | 1.000 | 1.000 | 0.357 | 1.000 | 53.57 | 865 |
| V4 | + contextual chunk headers | 1.000 | 1.000 | 1.000 | 0.357 | 0.983 | 53.24 | 865 |
| V5 | + per-company retrieval for comparisons | 1.000 | 1.000 | 1.000 | 0.357 | 0.992 | 53.40 | 865 |
| V6 | + abstention (unknown company, uncovered year, metric absent) = **submitted code** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **60.00** | 865 |

Full per-question output: `ablation_results.csv`, `results.csv`.

### 2.1 B0 → V1: better chunking alone made retrieval worse (0.348 → 0.239)

This is the least intuitive result in the table, and it is real: replacing plain text extraction with
table-aware chunking *lowered* recall and accuracy. Two reasons.

The naive splitter produces 228 long chunks that mix prose and numbers. Those long chunks happen to
contain the company name several times, so a BM25 query that still has the company name in it can
find them by name alone — a weak signal, but one that occasionally lands on the right page, which is
why B0's recall is not zero. Once chunking is structure-aware, the tables become 865 small chunks
that contain only numbers and row labels: the company name lives in the metadata and in the header
line, not in the body. With no metadata filtering, all 865 chunks look alike to BM25, and the five
slots fill with near-duplicate tables from the wrong company. Accuracy falls further (0.400) because
even when the right page is retrieved, the naive chunk has lost the row/column structure, so the
generator reads a paragraph of prose where a table used to be.

The lesson: chunking quality and retrieval quality are not the same thing. A better representation
makes the *right* evidence more useful, but it also removes the accidental lexical clues that were
doing the routing. Metadata has to take over that job.

### 2.2 V1 → V2: metadata filtering is the single largest win (0.239 → 0.674, +27 points)

Adding company and document-type filters plus the fiscal-year window moves recall from 0.239 to
0.674 and accuracy from 0.400 to 0.750. Of the 35 questions V1 missed, a dozen returned chunks from
a company the question never named — q030 asks about Brightwater Energy's cash and V1 returned
Orchid Bay Hotels, q051 asks about Northgate Robotics' receivables and V1 returned Corvane Pharma —
and most of the rest were comparisons where only one of the two companies was represented. Filtering
removes that class of error completely. The year window does the rest: the answer to "FY2023 gross
profit" sits in the FY2024 report, where 2023 is the comparative column, not in the FY2023 report.

Fifteen questions still fail at V2, and they fail in a new way: the company is now right, but the
block is wrong. q016 (Corvane Pharma gross profit, FY2024) retrieves "1. Letter to shareholders",
which mentions revenue and growth but not gross profit, instead of the income statement. q024 and
q046 fail the same way, landing in "Business overview" or "Management's discussion and analysis".
The cause is visible in the tokenised query: with the company name still in it, the narrative
sections — which repeat the company name a dozen times — outscore the table, which repeats it once.

### 2.3 V2 → V3: the tokeniser closes the gap (0.674 → 1.000, +13.6 points)

Three fixes, each worth a measurable number of questions.

- Removing company names from the query (`_query_tokens`) stops narratives from winning on name
  repetition; the ranking is now decided by the metric words.
- Normalising `FY2023` to `2023` makes the question's year match the table's column header, which is
  printed as a bare year.
- Plurals-first stemming makes "borrowing" match "borrowings" (q012) and "inventory" match
  "inventories" (q054); the synonym map covers "headcount" → "employees".

Recall and answer accuracy both reach 1.000 here. Everything after this row is about robustness,
not about finding evidence.

### 2.4 V3 → V4: contextual headers cost one answer (1.000 → 0.983)

Adding the `[company | doc_type | year | section]` line leaves recall unchanged — it is already
saturated — and *lowers* accuracy by one question: q044, "Orchid Bay Resorts' operating income in
FY2024", which is unanswerable because that company does not exist in the corpus. With headers, the
fixed generator answers `231.3`; without headers, it answers `NOT_FOUND`.

I checked this directly rather than trusting a single run: the same five chunks, eight generations
each. With the header line: 7/8 answers of `231.3`. Without it: 0/8, all `NOT_FOUND`. The header
makes the passage look like a legitimate, well-identified financial statement, and the generator
stops wondering whether the company exists.

I kept the header anyway, for two reasons. It carries the section title, which `format_context` does
not print, and that title is what tells the generator whether it is looking at an income statement or
at a note. On a corpus where each company has four documents and more than one fiscal year, that context is
worth more than one public question. And the cost is not really paid by the header: it is paid by
the absence of an abstention rule, which the next two steps fix.

### 2.5 V4 → V5: per-company retrieval is insurance, not a gain (0.983 → 0.992)

On the public set this changes nothing measurable: with metadata filtering and five slots, the top-5
already covered both companies in every comparison, so comparison recall was 1.000 from V3 onwards.
The 0.983 → 0.992 movement is generator noise on q044, not a retrieval effect: V4 and V5 retrieve
*identical* chunk sets for that question (verified by comparing `page_content`), and the same
context flips between `231.3` and `NOT_FOUND` across runs.

The component still earns its place, because the failure it prevents is visible earlier in the table:
at V1, q021 and q037 return chunks from only one of the two companies. Five slots are a scarce
resource, and without an explicit per-company quota a single dominant company takes all of them.

### 2.6 V5 → V6: abstention (0.992 → 1.000, +6.6 points)

At V5 the pipeline already returns `[]` for 5 of the 14 unanswerable questions — the ones whose
fiscal year falls outside the covered range, where the year window leaves no candidates at all.

The other nine are not caught by filtering, because filtering is skipped when no company is
recognised: a question about a company that does not exist leaves `matched_keys` empty, and an empty
filter means "search everything". So the model happily retrieves a peer's balance sheet and answers
with it. That is exactly what a comparison question naming one real and one fictional company is
designed to catch.

V6 adds two deterministic rules: unknown company → `[]` (5 questions), and a content word that never
occurs in the corpus → `[]` (4 questions: lobbying, carbon offset, churn, "largest single customer").
Rejected goes from 0.357 to 1.000, worth 6.43 points, and the total reaches 60/60, i.e. 75/75 with
Tasks 1.1–1.2.

### 2.7 Error analysis: what would still break on the private set

The public set is small enough that a perfect score is not evidence of robustness. The remaining
failure modes, in the order I would expect them:

1. **Abstention by vocabulary is fragile in both directions.** A private question can ask about a
   real metric that the corpus mentions in a different inflection than my stemmer produces (false
   abstention, a lost point on an answerable question), or a question about an unavailable metric
   whose word does happen to appear somewhere in the corpus (over-answering). The rule is a proxy for
   "the corpus has no evidence", not a proof of it.
2. **Column confusion inside a retrieved table.** A FY2023 question is answered from a FY2024
   report that prints 2024 and 2023 side by side. My lines read `2023: 897.8 | 2024: 1,002.4`, which
   is usually enough, but if the generator reads the current column the answer is wrong while the
   retrieval is right. This is invisible to recall@5 and shows up only as a wrong number.
3. **Tables split across chunks.** A long balance sheet is cut by rows; a row that sits at the top of
   the second piece may lose the section heading that says it is non-current. The caption is repeated,
   the section header is not, so the second piece starts with `[company | ... | 6. Financial
   statements]` and the rows continue without their sub-heading.
4. **More than two companies.** The per-company quota is written for two; with three it takes two
   chunks each and overflows the five-slot budget, so the last company is dropped.
5. **Document-type heuristics.** "Estimate" and "forecast" are treated as broker-note signals. A
   private question that asks for management's guidance using the word "estimate" would be routed to
   research reports and could miss the transcript.
6. **The q044 effect.** Contextual headers make an irrelevant passage look authoritative. Any
   unanswerable question that survives the vocabulary check will be answered confidently, not
   declined.

Given more time, the two changes I would make are: (i) verify the abstention decision against the
*retrieved* chunks rather than the global vocabulary — if none of the top-5 chunks contains the
metric's stem, abstain — and (ii) carry the section heading into every piece of a split table.

---

## 3. Reflection (Task 6)

**1. What kind of person would I want to be in that world?**

The person who decides what is worth doing, and who is accountable for the decision. In a world where
an agent can produce the deck, the model, the memo, the scarce role is not production — it is
direction and responsibility. I would want to be the one who can look at a plausible answer and say
"this is wrong, and here is why", and who is willing to put their name under the version that ships.
That is a narrower ambition than "being good at AI", and a harder one: it requires knowing the
domain well enough to distrust the output.

**2. Which of my current ambitions would still matter?**

The ones that are about understanding rather than output. I want to understand why a business earns
what it earns, why a market misprices a risk, why a regulator chooses the rule it chooses. An agent
can summarise a 10-K in seconds; it cannot tell me which line of that 10-K the analyst community is
quietly wrong about. The ambition that survives is the one that makes me the person who knows where
to look. The ambitions that were really about volume — publishing more, shipping more, being seen to
be productive — do not survive, and I do not miss them.

**3. What would I want to be known for beyond productivity and professional achievement?**

For being straight with people. For saying "I don't know" before the evidence arrives, and for
telling someone their model is wrong before it costs them money. In a world of cheap, fluent output,
trust becomes the scarce good: not trust that I can produce text, but trust that what I sign is
checked. I would like to be known as someone whose numbers can be used without a second check — and
as someone who taught the people around them to check anyway.

**4. What am I willing to struggle for, even when an agent could make the struggle unnecessary?**

The slow kind of understanding. I will still work a balance sheet by hand before I trust a
spreadsheet, derive an identity before I use it, and write the first draft of an argument myself
before asking a model to improve it. Not because the output is better — often it is not — but because
the struggle is where the judgment is built. I am also willing to struggle for people: teaching,
mentoring, the tedious work of making someone else competent. An agent can answer a question
instantly; it cannot make a junior colleague able to answer it next year.

**5. What skills, qualities, or experiences would still make me valuable?**

Framing a problem that has not been framed yet; knowing which evidence would change a decision;
detecting when a confident answer is ungrounded; reading a table the way a human reads it, with
suspicion about what is missing. Domain literacy matters more, not less: this homework taught me that
"gross profit" and "operating income" are different rows in the same statement, and no amount of
retrieval sophistication fixes a model that does not know that. Add to that the interpersonal side —
negotiating, persuading, sitting in a room with someone who is worried — which no agent currently
does well.

**6. If my value is no longer determined primarily by what I can do, how will I define who I am?**

By what I choose to attend to, who I serve, and what I refuse. If production is cheap, then taste,
attention and refusal become the signature. I would define myself by the problems I pick — small
firms in Hong Kong with no data team, students who cannot afford a tutor — and by the things I will
not do, such as shipping an answer I have not verified because it was cheap to produce.

**7. What should I start doing differently tomorrow?**

Three things. Keep a decision log: for every number I hand to someone, one line on where it came
from and how I checked it — this homework's q044, where a header made a passage look authoritative
and the model answered a question that had no answer, is exactly the kind of thing that log would
catch. Do one task per day entirely by hand, before delegating it, so that my sense of what "right"
looks like does not atrophy. And verify against the primary source, not against a summary: the
difference between a table row and a paragraph about the table is the difference between 75 and 55
points, and I only understood that by measuring it.

---

## 4. Repository layout and how to run

```
hw4.py               # the five functions (Tasks 1–3), provided code untouched
ablation.py          # Task 5: builds the B0–V6 variants and scores them
ablation_results.csv # output of the ablation
results.csv          # per-question output of the official runner
public_test/         # corpus, questions, ground truth, docs.json, tables.json
requirements.txt
```

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "..."          # or put DEEPSEEK_API_KEY=... in .env
python hw4.py --data-folder public_test
python ablation.py --data-folder public_test --output ablation_results.csv
```

`.env` and `.venv` are git-ignored; no API key is committed.
