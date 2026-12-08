# Op-ed Event Linking: finding the news behind an op-ed sentence

Ariana Daka · DS 700B Master's Project · NJIT · Advisor: Prof. Usman Roshan · December 2026

Opinion writers build on recent news but rarely link to it. Given **one citation sentence** from an op-ed and the
op-ed's date, this project returns a ranked list of news events from the year before, from an archive of 9.9 million
events, with the event the writer meant at the top.

- **Slides:** [`slides/daka_ariana_masters_project_oped_event_linking.pdf`](slides/daka_ariana_masters_project_oped_event_linking.pdf)
- **Interactive results:** https://arianadaka.com/op-ed-event-linking/: every test sentence before and after
  training, and a step-by-step replay of the research agent. The same page is in [`site/`](site/).

## Results (798 test sentences from 100 op-eds)

| Method | Right event at #1 | Top 10 | MRR |
|---|---|---|---|
| Keyword + embedder search, fused (RRF) | 42% | 69% | 0.514 |
| Qwen3-Reranker-0.6B, off the shelf | 29% | 72% | 0.431 |
| **Qwen3-Reranker-0.6B, LoRA fine-tuned** | **55%** | **77%** | **0.623** |

A near-duplicate of a key event (cosine ≥ 0.88) counts as right; a blind check of 20 such picks found 19 the same news.
Exact match only: #1 25% → 36%, MRR 0.356 → 0.468. The gain over search is +12 points at #1 (95% interval +9 to +16,
paired bootstrap over op-eds). For 83% of sentences a right event is in the top 100 candidates, the ceiling for the
reranker.

## How it works

1. **Answer key.** An LLM research agent reads each op-ed, lists every reference to a news happening, and for each one
   searches the archive with three tools (keyword search, meaning search, open an event), confirms a match, or
   rephrases and tries again. A harness check sends back any event it records without opening it. Disputed test
   matches were checked by hand. Prompt: [`prompts/agent_harness.md`](prompts/agent_harness.md).
2. **Step 1, candidates.** Keyword search (SQLite FTS5 / BM25 over 20M headlines) and embedding search
   (Qwen3-Embedding-0.6B over event vectors), fused with reciprocal rank fusion, top 100.
3. **Step 2, reranking.** Qwen3-Reranker-0.6B reads the sentence with one event and scores "is this the event the
   sentence cites?". Fine-tuned with LoRA (rank 16) on 2,055 sentences from 292 training op-eds: each example is the
   right event, up to 5 look-alikes (search rank ≤ 30 or agent-rejected) and unrelated events; near-duplicates of the
   right event are never used as negatives.

## Repository layout

```
scripts/   every research script (Python; a few shell wrappers)
prompts/   the agent's task prompt, and the two prompts of the earlier, abandoned story-level pipeline
slides/    the deck: PDF and PPTX
site/      the results page: index.html + data.json (op-ed text cut to excerpts) + fonts; ./serve.sh to view locally
```

### Scripts, by stage

**Final method (sentence level)**
- `igdata.py`: read-only access to the frozen research snapshot (events, articles, summaries).
- `citesearch.py`: first-stage search for one sentence: keyword, embedder, fused, and the date window rule.
- `cite_baseline.py`, `cite_kwcache.py`, `cite_pool.py`: untrained first stages and their candidate lists.
- `reranker.py`, `cite_rerank.py`: the reranker prompt and scoring; off-the-shelf reranking.
- `cite_traindata.py`, `cite_train_reranker.py`: training data and LoRA fine-tuning of the reranker.
- `cite_train_embedder.py`, `qencoder.py`, `cite_eval_embedder.py`: fine-tuning the embedder's sentence side (did not help).
- `cite_lenient.py`, `cite_bootstrap.py`, `cite_errors.py`, `cite_fusion_check.py`, `make_sib_check.py`: scoring
  with near-duplicates, paired bootstrap, error analysis, fusion check, the blind near-duplicate check.

**Answer key (research agent)**
- `build_index.py`, `build_event_lookup.py`: the research search indexes (FTS5 + vectors).
- `tool_server.py`, `tool.py`, `replay_calls.py`: the agent's tools (kw / vec / open), served on localhost.
- `run_lean.sh`, `run_lean_batch.sh`, `resume_lean.sh`: the agent as a headless Claude process.
- `kimi_agent.py`: the same agent on open models (pydantic-ai), with the open-before-record harness check.
- `prep_harness.py`, `prep_run.py`, `prep_kimi_batches.py`: agent inputs.
- `verify_events.py`, `harness_stats.py`, `harness_report.py`, `assemble_gold.py`: verification and answer-key assembly.
- `build_review_set.py`, `judge_pairs.py`, `judge_agreement.py`, `make_decoys.py`, `make_kimi_check.py`,
  `compare_agents.py`, `compare_pilot.py`, `compare_runs.py`, `dump_review.py`, `render_opeds.py`: human review,
  model judges and agent comparisons.

**Corpus and earlier op-ed-level work** (before switching to single sentences)
- `recent_filter.py`, `textprep.py`, `tail_check.py`, `topic_spread.py`, `prep_recount.py`, `merge_recount.py`: corpus cut and cleaning.
- `prep_recon.py`, `validate_extract.py`, `prefilter.py`, `eval_prefilter.py`, `phrase_search.py`, `deep_check.py`,
  `verify_pairs.py`: the first, story-level pipeline.
- `eval_baseline.py`, `rank_baselines.py`, `score_rankings.py`, `ceiling.py`, `rerank.py`, `adapter_poc.py`:
  op-ed-level baselines (thesis as the query: at most 47% of sources reach the candidate list).

**Presentation**
- `export_site_data.py`: exports everything the results page shows; `build_public_site.py`: the excerpt-only copy.
- `snap_terminal.py`: terminal screenshots; `build_viewer_db.py` + `viewer_metadata.json`: a Datasette viewer.

## Running

The scripts ran on a single-GPU server (RTX 3080) against a research snapshot of ThinkPattern's news archive.
**The data is not included:** the archive belongs to ThinkPattern, and the op-eds belong to their publishers.
Main dependencies: Python 3.11, PyTorch, transformers, peft, sentence-transformers, numpy, pydantic-ai, sqlite-vec.
About twenty scripts (data collection, the agent, and the embedder wrapper) import helpers from ThinkPattern's
private backend (`perspectives.common`: database config, embedder, LLM client), so they document the method but do
not run on their own. API keys are read from the environment; none are stored here.

Results page: `cd site && ./serve.sh` → http://localhost:8000.

---

Data collected and processed by ThinkPattern.
