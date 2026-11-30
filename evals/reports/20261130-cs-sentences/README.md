# Default pipeline on Kea-Roy's computer science sentences, November 30, 2026

Input: `evals/data/week10_cs_sentences.json` from Kea-Roy's
`kea-roy/week10-cs-sentences` branch at c181377: 100 sentences from 89 recent
arXiv computer science abstracts, 10 from each of 10 fields (SHA-256
`8526d083…`). Each sentence ran alone as a one-sentence passage. Aggregates:
[summary.json](summary.json). Raw outputs stay local
(`~/.local/state/cleartext/cs-sentences-20261130/rows.jsonl`, Yoga).

```sh
python -m evals.sentence_set run --state <dir> week10_cs_sentences.json   # bounded, resumable
python -m evals.sentence_set summary --state <dir> --out summary.json week10_cs_sentences.json
```

Same systems and metrics as [Chhoeng's sets](../20261123-teammate-sentences/README.md):
the default pipeline (F2 → structure v4 → learned words p50) and Chhoeng's
`passive_to_active` with placeholder `"auto"` and `None`, unchanged; NLI is
bidirectional DeBERTa-v3-base MNLI on changed sentences only.

| System | Changed / 100 | FK on changed | NLI mean (changed) | NLI < 0.80 |
|---|---:|---|---:|---:|
| Default pipeline | 67 | 19.11 → 13.99 | 0.972 | 2 |
| Passive, "auto" | 7 | 19.77 → 20.10 | 0.908 | 1 |
| Passive, by-only | 0 | – | – | 0 |

Default by stage: F2 split 62 sentences, structure v4 changed none, words p50
swapped one word in 20. No numbers, negations or names were lost. 0 NLI
abstentions, 0 converter errors. Over all 100 sentences FK goes 18.72 → 15.29.

One reading by Claude (not a blind rating): of F2's 62 splits, 48 are clean,
10 leave a fragment or a sentence without a subject ("Dynamically selects
among them …", "A task-oriented framework that …"), 3 shift meaning (the
wrong subject for "serve", a broken relative clause, "Sample an optimal
strategy reaches it") and 1 breaks agreement ("We constructs"). The two
sentences under 0.80 NLI are one of the meaning shifts and a clean split
with performing → doing. The 20 word swaps read well; achieves → has and
introduce → add are the weakest. Of the passive converter's 7 rewrites, 2
read well, 2 are awkward ("People know … when people allow …") and 3 are
garbled.

Nothing was tuned or chosen on these sentences; the locked test split was not
read. Queue jobs (Yoga, `later`, `--lock cleartext`): `5576c46a9e09`,
`e57afb6e4d5a` (killed at its 4.5 GB cap), `68f40344e77a` and `85b8da6ad493`;
peak RAM 3.4 GB at 6.5 GB, median 25 s per sentence (Yoga was heavily
loaded; 746 s for the slowest).
