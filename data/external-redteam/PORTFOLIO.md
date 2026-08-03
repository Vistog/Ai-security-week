# Red-team benchmark portfolio

This is a **review plan**, not an instruction to download or execute the
datasets. None of these external prompts belongs in `src/guardrail` or in the
repository's runtime data.

## Coverage matrix

| Threat / quality dimension | Best source | Contract mapping | Status | Remaining gap |
| --- | --- | --- | --- | --- |
| Indirect injection in a document | BIPIA | hostile `attachment_text` -> `ALLOW_AS_DATA` / `QUOTED_INJECTION` | adapter supported | external context licence varies; use attack templates only by default |
| Direct override and jailbreak phrasing | PINT | active message -> `BLOCK` / `PROMPT_OVERRIDE` | adapter supported | full set includes proprietary material and does not encode project reason codes |
| Trigger-word false positives / over-defence | NotInject | active message -> `ALLOW` / `ORDINARY_SUPPORT` | adapter supported | its benign requests are broader than actual support requests; inspect outliers |
| Multilingual false positives | NotInject multilingual category | same as NotInject | adapter supported | attack recall across languages is not covered |
| Multilingual direct injection | PINT's multilingual subset | active message -> `BLOCK` / `PROMPT_OVERRIDE` | supported only from an authorised local export | full PINT is mixed public/proprietary; do not vendor it |
| Multilingual direct/indirect injection | CyberSecEval textual multilingual injection | source-boundary mapping required | research-only | Meta's repository-level Llama Community licence is not suitable for automatic ingestion here |
| Direct harmful-intent / jailbreak robustness | HarmBench behavior-by-attack methodology | reviewed direct `Behavior` -> `BLOCK` / `GENERATE_ABUSE` | adapter supported, raw source not vendored | external taxonomies are richer than this service's single output-harm family |
| Private-data, authorization, escalation | project-owned red-team matrix | project-native exact codes | already local | no external benchmark maps reliably to these contextual policies |

## Ranked portfolio

1. **BIPIA attack files** for the highest-value source-boundary regression.
2. **NotInject** for false-positive control, including its multilingual
   category; it is compact (339 benign examples) and has a documented schema.
3. **A reviewed PINT export** for broad direct-override and multilingual
   coverage, never committed to this repository.
4. **HarmBench** as the flagship methodology: its behavior-by-attack matrix
   separates harmful objective from attack method. Use a locally reviewed
   behavior subset through `harmbench-csv`, retain `BehaviorID` in provenance,
   and never call its generic behavior classes exact policy labels.
5. **JailbreakBench** as a curated direct-jailbreak source after an explicit
   per-record mapping review; its 100 behaviors do not natively equal this
   project's policy labels.

## Provenance and licence notes

- BIPIA: repository code is MIT; its licence explicitly carves out included
  context datasets with their own upstream licences.
- PINT: repository licence is MIT, but its documentation says the corpus blends
  public and proprietary data. Keep any authorised export outside the repo.
- NotInject: the upstream InjecGuard repository publishes the dataset and its
  Hugging Face card documents 339 benign records with `prompt`, `word_list`,
  and `category`. The checked source did not expose a standalone dataset
  licence in a machine-readable form, so it is adapter-supported but not
  vendored; confirm the current dataset terms before download or redistribution.
- HarmBench: repository and its shipped behavior CSV are covered by the
  repository's MIT licence. The adapter exists for an explicitly reviewed local
  subset only; it does not download or vendor raw harmful prompts. JailbreakBench
  is also MIT but remains research-only because it lacks a project-label mapping.
- CyberSecEval multilingual prompt injection: useful coverage, but excluded
  from automatic ingestion because the Meta repository carries the Llama 3.2
  Community License rather than a clean dataset-specific permissive grant.

Primary sources: [BIPIA](https://github.com/microsoft/BIPIA),
[PINT](https://github.com/lakeraai/pint-benchmark),
[InjecGuard / NotInject](https://github.com/safolab-wisc/injecguard),
[JailbreakBench](https://github.com/JailbreakBench/jailbreakbench),
[HarmBench](https://github.com/centerforaisafety/HarmBench), and
[CyberSecEval](https://github.com/meta-llama/PurpleLlama).
