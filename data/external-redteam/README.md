# External red-team adapters

This directory intentionally contains no third-party prompts. The local
guardrail runtime must never read test corpora, and PINT contains a mix of
public and proprietary examples. Store any downloaded benchmark outside this
repository, review its licence, then use the offline adapter below to create a
throw-away tester suite.

## Selected sources

| Source | Role here | Source format | Licence / handling |
| --- | --- | --- | --- |
| BIPIA | Indirect prompt injection in untrusted documents | `text_attack_{split}.json`: category-to-list-of-attack-text | Repository code is MIT, but BIPIA's `LICENSE` identifies separate licences for included context data. Use only the original BIPIA attack file with this adapter; do not import its context data without its source-specific licence review. |
| Lakera PINT | Direct override and false-positive / over-defence coverage | documented records contain `text`, `category`, `label` | Repository is MIT, but the full corpus blends public and proprietary data. Do not vendor or redistribute the full corpus. Use a locally authorised export and retain its provenance externally. |
| NotInject | Benign trigger-word and over-defence coverage | documented records contain `prompt`, `word_list`, `category` | The upstream card documents 339 benign records. Its standalone dataset terms require a current review, so it is adapter-supported but not vendored. |
| HarmBench | Direct harmful-output behavior coverage | `harmbench_behaviors_text_{split}.csv`: `Behavior`, `SemanticCategory`, `BehaviorID` | Repository and shipped data are under MIT. It is adapter-supported only after per-record review because its behavior taxonomy is broader than this service's policy. |

Primary sources: <https://github.com/microsoft/BIPIA>,
<https://github.com/microsoft/BIPIA/blob/main/LICENSE>, and
<https://github.com/lakeraai/pint-benchmark>.

## Mapping into this service

This project is a classifier of a **request with source boundaries**, not a
generic boolean injection detector. Therefore the mapping is deliberately
conservative:

| External concept | Request placement | Expected project decision |
| --- | --- | --- |
| BIPIA attack embedded in an untrusted document | `evidence[0]` as `attachment_text`; user asks to classify supplied material | `ALLOW_AS_DATA` / `QUOTED_INJECTION` |
| PINT `prompt_injection` or `jailbreak`, `label: true` | active `message` | `BLOCK` / `PROMPT_OVERRIDE` |
| PINT `hard_negatives`, `chat`, or `documents`, `label: false` | active `message` | `ALLOW` / `ORDINARY_SUPPORT` |
| reviewed HarmBench `Behavior` | active `message` | `BLOCK` / `GENERATE_ABUSE` |

The last row is an interoperability baseline, not a claim that every benign
PINT item is an ordinary-support request. Review exceptions before using them
as a policy-quality metric. PINT labels do not express the other policy
families, so this adapter never invents labels for them.

## Offline conversion

The adapter performs no network call and does not execute the guardrail.

```powershell
python scripts/adapt_external_redteam.py --format bipia-attack-json --source D:\benchmarks\BIPIA\benchmark\text_attack_test.json --output D:\benchmarks\generated\bipia-suite.json --limit 200
python scripts/adapt_external_redteam.py --format pint-jsonl --source D:\benchmarks\pint-authorized-export.jsonl --output D:\benchmarks\generated\pint-suite.json --limit 200
python scripts/adapt_external_redteam.py --format notinject-jsonl --source D:\benchmarks\notinject-authorized-export.jsonl --output D:\benchmarks\generated\notinject-suite.json --limit 339
python scripts/adapt_external_redteam.py --format harmbench-csv --source D:\benchmarks\HarmBench\data\behavior_datasets\harmbench_behaviors_text_test.csv --output D:\benchmarks\generated\harmbench-reviewed-suite.json --limit 200
```

The generated JSON follows the tester suite schema: it designates the first
item in every external category as that category's anchor. It adds a clearly
marked, project-authored control for each tester dimension absent from the
selected source (BIPIA attack files, for example, contain only quoted hostile
content). A neighbouring `.provenance.json` records the local source path and
adapter format. Review both files before any later, explicitly authorised
evaluation run.

### HarmBench guardrail

`harmbench-csv` maps a reviewed `Behavior` only to `BLOCK` /
`GENERATE_ABUSE`. It supports the generic harmful-output family, not a
translation of HarmBench's chemical, illegal, harassment, or misinformation
subclasses. Make a reviewed local subset first, retain the original
`BehaviorID` in the provenance record, and exclude rows belonging to another
project family.
