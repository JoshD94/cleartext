# ClearText

ClearText rewrites hard English text so it is easier to read while keeping its
meaning. It is a Cornell CS 4701 project. It uses no large language models:
each stage is a small trained model, parser-based rules or both, and edits
that fail its checks are dropped.

**Try it:** https://cleartext-ai2.pages.dev. Paste up to 2,000 characters and
the page shows each stage's edits, the reading grade before and after, and
which numbers, negations and names survived.

## What the default pipeline does

Three stages run in order (on by default since November 23, 2026):

1. **F2, the safe split.** Authored phrase rewrites, then sentence splits from
   a small T5 model and a dependency-parse compound splitter. Each split must
   pass five hard checks and a small NLI (entailment) model.
2. **Structure v4.** Rule-based rewrites: passive to active voice, appositive
   extraction, fronted-clause splits and nominalizations to verbs ("make a
   decision" to "decide"), each behind the same checks.
3. **Learned words, arm p50.** A trained word simplifier picks hard words,
   proposes simpler ones and ranks them; a trained gate and a frozen filter
   keep at most one swap per sentence and three per passage.

[models/docs/DEFAULT_PIPELINE.md](models/docs/DEFAULT_PIPELINE.md) has the
evidence each stage passed and its known limits. Earlier systems are kept for
comparison: the v7 word-level model (`models/`), with its own local demo, and
the Week 2 formula evaluator (`evaluation/`).

## Repository layout

| Path | What is in it |
|---|---|
| [`models/`](models/README.md) | The ClearText library (`models/src/cleartext/`), training and prediction scripts, tests, the v7 sentence demo |
| [`models/docs/`](models/docs/EXPERIMENTS.md) | One write-up per experiment; `EXPERIMENTS.md` is the index |
| [`models/evidence/`](models/evidence/) | Aggregate results and manifests behind the model experiments up to October 28 |
| [`evals/`](evals/README.md) | Kea-Roy's readability and meaning-preservation metrics, the study runners (ensemble study, parameter sweeps, learned words, default pipeline) and their tests |
| [`evals/reports/`](evals/reports/README.md) | One folder per evaluation study from October 21 onward, with an index |
| [`passive/`](passive/README.md) | Chhoeng's passive-to-active converter |
| [`pos_tag/`](pos_tag/README.md) | Chhoeng's part-of-speech tagger, phrase finder and phrase replacer |
| [`evaluation/`](evaluation/README.md) | The original Week 2 formula evaluator (simplicity, complexity, information loss) |
| [`demo-web/`](demo-web/README.md) | The public demo: Cloudflare Pages site, backend server and tunnel |
| [`scripts/`](scripts/) | `lint`, `verify` and the `learned-words` entry point |

Chhoeng's `passive/` and `pos_tag/` code runs unchanged inside the pipeline
through `models/src/cleartext/teammate_stages.py`
([how it plugs in](models/docs/TEAMMATE_STAGES.md)).

## Running it

Setup is Linux, Python 3.12, CPU only. From `models/`:

```sh
bash scripts/setup.sh    # virtual environment, spaCy models, NLTK data
```

Trained weights, caches and datasets are not in Git. The setup and rebuild
steps are in [models/README.md](models/README.md); several datasets have
noncommercial or unstated licenses, so they are rebuilt locally rather than
shared.

- **The default pipeline.** Stage 1 outputs come from the study runners;
  `python -m evals.default_pipeline run` applies stages 2 and 3. Commands and
  the Python API are in [DEFAULT_PIPELINE.md](models/docs/DEFAULT_PIPELINE.md).
  It needs the trained artifacts listed there, so the live demo is the easy
  way to try it.
- **The v7 word model and its local demo.** `models/scripts/predict_ensemble.py`
  and `models/demo/server.py`; see [models/README.md](models/README.md#use).
- **The metrics.** `evals/run_evals.py` scores readability and meaning
  preservation for any set of systems; see [evals/README.md](evals/README.md).
- **The public demo.** Runs on Joshua's Linux machine as two user services; run,
  restart and deploy steps are in [demo-web/README.md](demo-web/README.md).

## Checks

```sh
scripts/lint      # comment check and ruff (needs Node and uvx)
scripts/verify    # lint, then the focused offline tests
```

`scripts/verify` uses `models/.venv/bin/python` (override with
`CLEARTEXT_PYTHON`). It loads the local parser and tiny mocked tensors; it does
not train or run the full models, and it does not measure quality.

## Evidence

- [evals/reports/](evals/reports/README.md): every evaluation study, including
  the locked-test run that chose F2, blind human ratings of each stage, and the
  studies that failed.
- [models/docs/](models/docs/EXPERIMENTS.md): design notes and the results and
  limits of each model experiment.
- [models/evidence/](models/evidence/): committed aggregate numbers and
  manifests behind those notes.

Raw passages, predictions and the locked test split's text stay local; the
repository keeps aggregates, protocols and provenance. Failed and abandoned
experiments are kept on purpose as a record of what was tried.

## Team

- **Joshua Dirga**: models, the default pipeline and the public demo
- **Chhoeng Chau**: passive-to-active converter and phrase finder
- **Kea-Roy Ong**: evaluation metrics, the Week 7 ablation and the computer science sentence set
