# Local evaluation protocol

Run from the directory containing `configs/default.yaml` with the project dependencies and local model weights installed.

```bash
python -m src.teleagent_rag.evaluation.paired both
python -m src.teleagent_rag.evaluation.grade data/results/pilot/short_answers.json data/results/pilot/grades.csv
```

The first command writes a fresh run under `data/results/local/`. Use `paired` or `short_answers` instead of `both` for a single suite. The second command checks the saved pilot grades against the stored answers and sources, then recomputes the counts. For fresh grades use the new report and an unused CSV path. Run once to create the form, complete it and run again. Never reuse grades across changed answers or sources.

## Paired multiple choice

- Use the same question parsing and seed-42 shuffle as `training/lora_finetune.py`. That script reserves 500 positions. This does not establish that the published weights or the router never saw these questions.
- Take the first 50 as a random slice. Add eight distinct, purposefully selected questions from the remaining 450 to increase coverage. Keep the 50-question estimate separate from the enriched 58-question pilot. Both are small.
- Before inference, check for positive evidence in `data/faiss_indexes/main_meta.json`. The [scope manifest](../data/evaluation/scope.csv) lists 11 supported items, including three from the random slice. Other rows are outside the confirmed set. Absence from this list does not prove absence of a supporting clause. The separate Standards specifications group uses the original dataset category and includes other releases and IEEE standards.
- Each manifest row gives the original TeleQnA ID, spec and clause or page, zero-based metadata row and a literal evidence fragment. Some extracted section IDs are page numbers. The runner checks the document and fragment before scoring. Within each result, `retrieved` lists metadata row numbers in rank order.
- Both arms use the same loaded 3B NF4 model, LoRA, system prompt, question, options and greedy eight-token cap. Alternate which arm goes first. Only the RAG arm adds context. It uses the expanded dense query, original BM25 query, RRF, 15+5 policy and at most 20 reranker candidates. Below 0.50, widen once without the router reservation. Keep five results and show the first four truncated to 500 characters each. There is no relevance-based switch to closed-book in this comparison.
- A leading in-range number or `Option N:` selects a choice. Invalid responses count as errors. The JSON retains the raw completions. This tests retrieval with a fixed MCQ prompt. Planning, conversation, verification and open-ended generation retries are excluded.
- Wins and losses count questions where only one arm was right, from the RAG perspective. The literal anchor flags diagnose whether a reference fragment survived retrieval and prompt truncation. Equivalent passages can use different wording. Inspect the excerpts before attributing an error to retrieval or generation.

## Short answers

The [25 cases](../data/evaluation/short_answers.csv) are AI-curated from the indexed Rel-17 material. Cases and reference answers were fixed before generation. Several questions share a clause, so treat these as targeted checks. Codex drafted the references and reviewed the answers separately from the runtime verifier. These judgments are unblinded and await validation by a human domain expert.

Each case calls `query(use_memory=False)` with the same request for one short sentence and a numbered citation. The normal graph, similarity verifier, optional planner and three-draft limit remain enabled. Score the returned text independently of the runtime verification flag.

1. **Correct** requires the requested fact, including all requested components, with no material error affecting that fact. Accept equivalent terminology. Score source attribution separately from factual content. A refusal, omission or contradiction fails.
2. **Supported** requires explicit valid `[Source N]` references whose returned source previews support the requested fact. Ancillary details are outside this citation metric. A missing or out-of-range citation, a merely topical match or an excerpt too short to verify the claim fails. Grade this separately from correctness. This strict measure assesses the evidence visible through the public source list, which truncates each passage to 200 characters. A full document may contain additional support.
3. Record the reason for each decision. Report counts over all questions, along with how many have valid citation numbers and how many pass both checks. Keep the similarity pass flag for error analysis only.

## Timing

Use wall time from a monotonic clock, after initialization and index preparation. Include the first request, with no separate warm-up. Each MCQ arm is timed separately, including retrieval in the RAG arm. Short answers include all graph retries. Exclude file writes and external grading. Percentiles use NumPy linear interpolation. Small-sample p95 is sensitive to individual slow runs. Hardware load can change results.

## Pilot observations

The [paired run](../data/results/pilot/paired.json) used one loaded model and adapter. An initial parser accepted only bare numbers and rejected option-prefixed output. The saved run repeats the full fixed sample in both conditions with the corrected parser. Of 58 questions, 42 triggered the broader search. Seven of 11 reference fragments appeared in the final five passages and five survived the MCQ prompt budget. The prompt flags were recomputed from the recorded top passages after correcting a reporting bug that cleared context when the baseline ran second. The original predictions and timers are unchanged.

The three confirmed-scope losses had different causes.

| TeleQnA ID | Observation | What to check next |
|---|---|---|
| 1241 | The prompt contained the rule for TRS bit 0 in metadata rows 3554–3555. The question asked about bit 1, explained immediately before them in row 3553. The model answered with the bit 0 rule. | Include adjacent text when a rule crosses a page boundary. |
| 1185 | Row 16521 was ranked first. The definition of maxCBR-Config-r16 starts at character offset 1289, beyond the 500-character cutoff. The model chose 16 instead of 8. | Select a window around the relevant identifier before generation. |
| 3771 | The GERAN glossary row was missing. The completion began spelling the expansion and supplied no option number within eight tokens. | Track output-format errors separately. The ordinary glossary shortcut is outside this MCQ experiment. |

The two in-scope gains were the sidelink physical channel (4933) and the later-ending PDCCH candidate (9001). For 9001 the prompt included the target rule. These comparisons are too small to show a general improvement.

The [short-answer run](../data/results/pilot/short_answers.json) illustrates a separate limitation. All 25 final drafts passed the runtime similarity check, including Q14, which denied that RRCRelease can suspend a connection. The benchmark reference in TS 38.331 clause 6.2.2 explicitly permits suspension. Q15 named E1 correctly but cited source 5, whose preview omitted the evidence available in sources 1 and 2. Q19 and Q20 gave correct clause references in prose, which do not qualify as bracketed source links.

During most of the paired run an earlier interactive TeleAgent session was also loaded. It was closed near the end of that run, before short answers began. The model was already warm from the MCQs when short answers started. No claim about isolated GPU throughput or peak memory is inferred from these timings.
