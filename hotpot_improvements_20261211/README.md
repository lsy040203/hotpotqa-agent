# Dynamic HotpotQA: current v3 state and feature contract

Updated locally on 2026-12-12. Current code uses `hotpot-dynamic-features-v3`, `hotpot-semantic-rules-v3`, `runtime-export-v3` and `history-dual-lexical-rrf-v2`. The numbered sections below the historical heading describe the earlier v1 delivery; this section supersedes their implementation status. No new learned weights, server deployment or official EM evaluation exist.

Detailed Chinese architecture, plan mapping, evidence and reproduction commands: [05_语义状态与双视图检索补齐_20261212.md](../experiments/hotpot_state_design_20261211/项目讲解/05_语义状态与双视图检索补齐_20261212.md).

## Current implementation

| Module | Implemented behavior | Limits |
| --- | --- | --- |
| `evidence_state.py`, `semantic_rules.py` | Incremental official history; explicit sourced predicates; nested bridge binding; per-subject comparisons; conflicts clear readiness | English templates only; lexical identity assumptions; no general entity linking/coreference/entailment |
| `evidence_index.py` | Task-local read-only evidence chunks; exact document/event/offset provenance; top6 lexical retrieval | Paragraph fallback, 1,800 Unicode characters, overlap160; these are not tokenizer tokens |
| `dynamic_features.py` | Same ordered 40 formulas with versioned semantic inputs | v1/v2/19/34-dimensional data or weights must not be mixed; retraining has not occurred |
| `experience_retrieval.py` | Separate task and state lexical views, top20 each, RRF(k60), top5 distinct trajectories; refresh on new evidence/conflict/stagnation | CPU lexical recall, no dense model; same-task excluded, historical answers and document IDs cannot become current facts/actions |
| `query_planner.py`, `short_guidance.py` | Gap-driven deduplicated proposals; requested field, missing relation, one real advisory action, optional sourced evidence; at most3 skills/default900 characters | Temporary document-ranking heuristic; query changes caused a support-candidate regression in the six-question development check |
| `sample_export.py` | Runtime-only features and explicit availability; separate oracle sidecars with unknown masks and group exclusion reasons | No fabricated negatives/readiness labels; real reviewed candidate judgments are still required |
| `prepare_pilot.py`, `collect_pilot.py` | Frozen stratified2,000-question train-only manifest and bounded six-question official search/read sampler | Only six questions executed, four actions each; no LLM rollout or finish/EM; raw outputs stay under ignored `local_samples/` |

Question decomposition and answer certification are separate audit fields. v3 preserves year-specific team identity, spatial order, occupational attribute and neonatal/function-count scope. Complex profile constraints, exclusive occupation choices and spatial order remain unresolved. Unsupported or missing evidence cannot certify readiness. Test fixtures do not establish open-domain QA quality.

Absent model-call/time counters remain explicit unknowns in `budget_known` and `feature_available`; numeric zeros are placeholders. Assistant text detection remains an explicit callback because the unchanged official planning interface does not provide assistant prose. Advice to call `hotpotqa_step` never calls it or forces submission; only a valid acknowledged tool event records submission.

## Current evidence and reproduction

From the workspace root:

```powershell
& ./hotpot_improvements_20261211/run_checks.ps1
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m hotpot_improvements_20261211.offline_replay --output hotpot_improvements_20261211/local_samples/replay_recheck.json
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m hotpot_improvements_20261211.prepare_pilot
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m hotpot_improvements_20261211.collect_pilot --output hotpot_improvements_20261211/local_samples/pilot6_fresh_recheck --max-actions 4
```

The sampler refuses to overwrite an existing directory; use a fresh name. `jsonschema` is a check/export dependency; runtime requires standard Python libraries. Official resources and public trajectories must remain in the starter layout. No model/API credentials are needed for these commands.

- 55 tests passed, including adverse scope/identity/quantity and source-boundary cases.
- [v3 full replay](reports/public_1000_replay_v3_20261212.json): 1,000 public trajectories, 3,431 steps, 54,483 vectors, 440 successful distinct-per-task reads, 441 chunks, zero invariant failures. Only26 question templates matched; zero semantic slots were supported and zero tasks candidate-ready. This is development replay with inferred historical validity, not blind validation or accuracy measurement.
- [Train pilot comparison](reports/train6_pilot_comparison_20261212.json): same six frozen train questions; each version used24 official search/read actions,18 reads,30 snapshots,204 candidate rows, zero model calls. v3 decomposed6/6 questions but only1/10 final slots was supported; no candidate-ready tasks. Strong-positive state-candidate rows fell21 to11 after query changes; unknown rows183 to193. Neither run contains verified negatives or eligible ranking groups. Both are `training_ready=false`.
- Frozen2,000 manifest quotas: bridge easy323/hard264/medium1030; comparison easy78/hard65/medium240. This is a manifest, not2,000 completed trajectories.

Current contracts: [features_v3.json](contracts/features_v3.json), [semantic_rules_v3.json](contracts/semantic_rules_v3.json), [sidecar runtime binding](contracts/sidecar_policy_runtime_v3.json). The original schemas and v1/v2 contracts/reports are preserved. Missing comparison labels and narrow semantic coverage still block batch data generation and training; the official service integration and submission-parser audit remain future work.

## Historical v1 delivery (preserved)

CPU-only, standard-library runtime implementation in a new directory. This does not modify the official environment, model service, agent loop, scoring or budgets. No weights are trained or loaded.

## Stage 1

`evidence_state.py` ingests official-shaped history incrementally, verifies response shape and discovered IDs, retains the earliest successful read per ID, and records source spans for surface entity mentions and relations. It never opens a database or document file. Search-only candidates contain title/snippet metadata; unsolicited bodies are dropped. `dynamic_features.py` implements the ordered 40 dimensions from `../experiments/hotpot_state_design_20261211/features.json`. Old feature/model versions are rejected.

Semantic extraction is deliberately limited: surface mentions are not identity resolution; `mentions` relations are lexical, not employer/author/operator facts. A narrow explicit present-tense publication-type rule supports direct questions only. General multi-hop relations, implicit coreference and comparison slots remain unknown. Reading two or more documents never implies readiness. Contradictory publication-type values block readiness and retain both sources.

Official query signatures preserve Unicode, underscores, the first-40-token cutoff, stopword fallback, and sorted distinct terms. This differs from the old accent-folded query control. Signature equality indicates a repeat risk, not a guarantee that every future result is equivalent.

`PlanningInput` exposes action history but no model-call/time counter. Remaining actions are counted from tool attempts (50 maximum); absent call/time budgets use conservative zero feature values and are explicitly absent from `DynamicState.budget_known`. They must not be interpreted as measured exhaustion. A caller can provide real counters through `set_budget`. Model-text detection needs the separate `model_text` callback because the official planning input does not contain assistant prose. This callback never submits an answer.

Historical public trajectories lack validity flags. The runtime requires explicit Boolean validity; a separate replay adapter will infer protocol consistency and report that limitation. Submission requires a valid tool record with the official acknowledgement, and never establishes answer correctness.

Run checks from the workspace root:

```powershell
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m unittest hotpot_improvements_20261211.test_evidence_state_features -v
```

These checks cover schema/source references, temporal prefixes and idempotence, malformed/illegal reads, multi-read retention, query semantics, duplicates, input whitelists, feature ordering/budgets, conflicts and submission. They are synthetic protocol checks, not model evaluation or QA quality evidence. `jsonschema` is needed by checks only.

The prior design's named `state_and_training_design.md` is absent locally; the schemas, feature specifications, skills, reference notes and Chinese design document remain available. No missing contract has been silently recreated.

## Stage 2

`experience_retrieval.py` builds an immutable CPU BM25-style historical-step index from an explicitly allowed public-experience or training-history manifest. It indexes each step's preceding observation and question and returns only source task/step/scope and generic operation routes. It neither infers historical success nor indexes finish arguments. This is separate from the current-task evidence bank and the frozen shared skills. New discovered IDs, new reads, explicit value conflicts, same-alias/different-title ambiguity and two or more no-gain steps refresh retrieval. Same-name ambiguity is a warning, not proof of incompatible identity. No histories are written back into the index during validation/replay.

`short_guidance.py` produces requested field, gap, recent evidence titles and one concrete advisory tool action. Discovered unread candidates are ranked with a documented temporary heuristic over the new features; no new learned ranker exists. Guidance warns about repeats, invalid calls, stagnation, ambiguity and explicitly supplied text-only finishes. No inferred untried query is represented as a completed action. Shared skill IDs identify the applicable frozen rules. `planning_adapter.py` provides a compatible optional PlanningAlgorithm adapter; it is not deployed to the server or substituted into any running service.

Run both check modules with `python -m unittest hotpot_improvements_20261211.test_evidence_state_features hotpot_improvements_20261211.test_short_guidance -v`. No model is called. The adapter inherits the official prepare contract that its corpus is the public expert library; callers of `ExperienceIndex` outside that adapter must pass a frozen allowlist and correct scope. This does not automatically audit arbitrary user-supplied datasets for split membership.

## Stage 3: existing trajectory replay

Run `python -m hotpot_improvements_20261211.offline_replay` from the workspace root. The default source is the official starter's local public 1,000-trajectory file. `--trajectories`, `--output`, and `--limit` override it. No corpus files or trajectory contents are copied into Git. The replay projects only action/observation/validity into runtime; score, success and reference-answer metadata are ignored. Missing validity is explicitly inferred from action and response shape, then discovered-ID and source checks apply independently. This cannot recover original runtime flags.

The 2026-12-11 full run passed: 1,000 trajectories, 3,431 steps, 54,483 candidate vectors, 440 distinct per-task reads and zero rejected records or invariant failures. It took approximately 105 seconds on the local CPU. Each prefix was checked for source/ID legality, candidate-only features, valid recommendations and idempotence. Final states passed JSON Schema. Full aggregate evidence is in `reports/public_1000_replay_report.json`.

The 1,000 historical finish acknowledgements do not imply correct answers. 614 trajectories had no reads; zero final states were judged candidate-ready by the deliberately narrow semantic rules. These findings expose the limitation of this short public corpus and current semantic extraction, rather than demonstrate improved QA. It is a development replay using existing public data, not held-out validation. Two same-alias/different-title ambiguity warnings were detected. Natural public traces did not exercise all repeat/invalid/text-finish cases; adversarial protocol checks cover those paths.

Run all 19 targeted checks with:

```powershell
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m unittest hotpot_improvements_20261211.test_evidence_state_features hotpot_improvements_20261211.test_short_guidance hotpot_improvements_20261211.test_offline_replay -v
```

The numeric contract check compares all 40 positions to hand-calculated expected values. Other checks compare query preprocessing directly with extracted official source statements and exercise the optional adapter using the real `PlanningInput`/`Guidance` classes. No server deployment or model evaluation has occurred.

## Remaining work

General grounded relation extraction, entity identity resolution, comprehensive comparison slots and multi-hop readiness are incomplete. Missing semantic outputs remain unknown. The current ranking is a transparent heuristic, not a retrained tree. Real call/time counters and assistant-text callbacks are not available through the unchanged official planning interface, so those inputs remain explicitly unavailable. Frozen 2,000-question training-state generation, offline sidecar labels, learned ranker training, server deployment and official EM evaluation are outside this three-stage implementation and have not run.
