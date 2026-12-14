# Engineering decisions

Each decision below was driven by behaviour observed in real output, not by assumption.

### 1. Column-aware reading order
- **Context:** policy wordings use two columns. Default text extraction read across both columns line by
  line, producing chunks that mixed unrelated sentences.
- **Decision:** read text blocks with coordinates and emit the left column, then the right; full-width
  blocks (titles, tables) separate the bands.
- **Result:** clauses read naturally; unit-tested with synthetic coordinates.

### 2. Repairing text before indexing
- **Context:** one brochure stored "benefit" with a ligature character, so keyword search never matched;
  another PDF stored letter-spaced words ("t o t h e C o m p a n y") with a real space between letters.
- **Decision:** NFKC normalisation; rejoin letter-spaced words using character gaps (letter spacing has
  no visible gap, word breaks do), which text alone cannot distinguish.
- **Result:** 0 ligatures and 0 letter-spaced chunks in the corpus (from 30 affected chunks).

### 3. Versioned, idempotent ingestion
- **Context:** after improving the parser, re-ingestion skipped every file because the PDFs, and their
  hashes, had not changed.
- **Decision:** store `pipeline_version` per document; skip only when file hash, embedding model and
  pipeline version all match.
- **Result:** parser changes reprocess everything automatically; repeated runs are safe (also required for
  at-least-once event delivery when ingestion is triggered by storage events).

### 4. Hybrid retrieval with strict keyword matching
- **Context:** vector search was stronger on natural questions, keyword search on exact clauses. A first
  hybrid version with OR keyword matching performed worse: PostgreSQL `ts_rank` has no IDF, so common
  words dominated the keyword list.
- **Decision:** fuse with RRF and keep the keyword side strict (AND); vector search provides recall.
- **Result:** hybrid results kept the best of both on the test questions.

### 5. Cross-encoder reranking
- **Context:** keyword-heavy annexure lists ("AMBULANCE COLLAR, AMBULANCE EQUIPMENT") ranked above the
  actual road-ambulance clause.
- **Decision:** rerank the top 20 hybrid candidates with a cross-encoder that reads question and chunk
  together.
- **Result:** the road-ambulance benefit moved to the top; a known weakness (rules buried in mixed-topic
  chunks) is tracked for clause-level chunking.

### 6. Query rewriting and per-plan retrieval
- **Context:** questions naming a plan ("...under Niva Bupa ReAssure?") returned no keyword matches,
  because documents rarely repeat their own brand name; "each plan" questions retrieved from only two
  insurers.
- **Decision:** the router applies the plan as a metadata filter and writes a clean search query;
  comparisons run one filtered search per plan in parallel with `Send`.
- **Result:** missing clauses reached the top results; every plan is represented; parallel retrieval
  3.9 s vs 7.3 s sequential.

### 7. Verified facts behind a tool
- **Context:** comparing numeric facts by searching four documents was slow (~8 s) and could vary between
  runs.
- **Decision:** extract facts once with an LLM (verbatim quote required and checked), verify each by hand,
  and expose them through a `lookup_plan_facts` tool with fixed SQL under a read-only role; search
  documents only for plans missing a fact, with verified facts passed first as sources.
- **Result:** fully covered comparisons in ~3.3 s with exact, cited values.

### 8. Definitions are not coverage
- **Context:** a comparison claimed a plan covered maternity because its Definitions section defines
  "maternity expenses".
- **Decision:** a prompt rule that definitions explain terms but are not evidence of cover, plus verified
  facts taking priority.
- **Result:** maternity comparison correctly reports exclusions and add-on-only cover.

### 9. Memory without leakage
- **Context:** with a checkpointer, state persists across turns; append-only lists would carry the previous
  question's sources into the next answer.
- **Decision:** a reducer that appends within a turn and resets on a new question; follow-ups are rewritten
  into standalone questions before retrieval.
- **Result:** multi-turn conversations ("and for HDFC?", "Can I reduce it?") resolve correctly.

### 10. Human handover with interrupt
- **Context:** claims and complaints need a person, and contact details must be valid.
- **Decision:** `interrupt()` pauses the graph; on resume LangGraph re-runs the node from the top, so the
  request is written only after the interrupts. Up to three attempts, contact masked everywhere.
- **Result:** the full pause / invalid reply / resume cycle is covered by a unit test that asserts exactly
  one request is created.

### 11. Client-side rate limiting
- **Context:** batch fact extraction exceeded the provider's per-minute quota (HTTP 429).
- **Decision:** one shared token bucket with a small burst, so an interactive turn (3-4 calls) runs
  immediately while batch jobs are paced; jobs are resumable.
- **Result:** extraction completes without quota errors.
