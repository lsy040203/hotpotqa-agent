# Dynamic HotpotQA v1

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
