# Dynamic HotpotQA v1

CPU-only, standard-library runtime implementation in a new directory. This does not modify the official environment, model service, agent loop, scoring or budgets. No weights are trained or loaded.

## Stage 1

`state.py` ingests official-shaped history incrementally, verifies response shape and discovered IDs, retains the earliest successful read per ID, and records source spans for surface entity mentions and relations. It never opens a database or document file. Search-only candidates contain title/snippet metadata; unsolicited bodies are dropped. `features.py` implements the ordered 40 dimensions from `../hotpot_state_design_20261211/features.json`. Old feature/model versions are rejected.

Semantic extraction is deliberately limited: surface mentions are not identity resolution; `mentions` relations are lexical, not employer/author/operator facts. A narrow explicit present-tense publication-type rule supports direct questions only. General multi-hop relations, implicit coreference and comparison slots remain unknown. Reading two or more documents never implies readiness. Contradictory publication-type values block readiness and retain both sources.

Official query signatures preserve Unicode, underscores, the first-40-token cutoff, stopword fallback, and sorted distinct terms. This differs from the old accent-folded query control. Signature equality indicates a repeat risk, not a guarantee that every future result is equivalent.

`PlanningInput` exposes action history but no model-call/time counter. Remaining actions are counted from tool attempts (50 maximum); absent call/time budgets use conservative zero feature values and are explicitly absent from `DynamicState.budget_known`. They must not be interpreted as measured exhaustion. A caller can provide real counters through `set_budget`. Model-text detection needs the separate `model_text` callback because the official planning input does not contain assistant prose. This callback never submits an answer.

Historical public trajectories lack validity flags. The runtime requires explicit Boolean validity; a separate replay adapter will infer protocol consistency and report that limitation. Submission requires a valid tool record with the official acknowledgement, and never establishes answer correctness.

Run checks from the workspace root:

```powershell
& 'D:/Users/anaconda_ts/python.exe' -X utf8 -m unittest experiments.hotpot_dynamic_v1.test_state_features -v
```

These checks cover schema/source references, temporal prefixes and idempotence, malformed/illegal reads, multi-read retention, query semantics, duplicates, input whitelists, feature ordering/budgets, conflicts and submission. They are synthetic protocol checks, not model evaluation or QA quality evidence. `jsonschema` is needed by checks only.

The prior design's named `state_and_training_design.md` is absent locally; the schemas, feature specifications, skills, reference notes and Chinese design document remain available. No missing contract has been silently recreated.
