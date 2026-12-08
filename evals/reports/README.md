# Evaluation reports

One folder per study, named by the date it started. Each folder has its own
README (or main Markdown file) with the question, the method, the result and
its limits. Folders hold aggregate numbers, manifests and provenance only; raw
passages, predictions and model weights stay on the machine that ran them.

Failed and abandoned studies are kept on purpose. They record what was tried
and why it was not adopted.

| Folder | What it asks or shows |
|---|---|
| [20261021-v7](20261021-v7/README.md) | The six-passage run behind the submitted October report: original text, dictionary baseline and the v7 word model |
| [week7](week7/ablation_table.md) | Kea-Roy's Week 7 module ablation (lexical, phrase, structure, combined; with and without guardrails), error analysis and runbook |
| [20261101-status-rerun](20261101-status-rerun/README.md) | Replays the October report exactly, then reruns the larger frozen benchmark with explicit trained-stack settings |
| [20261102-week7-ladder](20261102-week7-ladder/aggregate-results.json) | The Week 7 system ladder on the authored and sourced panels (tables in the `*-ladder.md` files) |
| [20261102-compound-boundaries](20261102-compound-boundaries/native/README.md) | First dependency compound splitter on 90 sourced passages: it changed 1 of 90 |
| [20261109-compound-tagger](20261109-compound-tagger/README.md) | A WikiSplit-trained tagger that decides where to split compound sentences |
| [20261109-ensemble-study](20261109-ensemble-study/README.md) | Which combination of the non-LLM stages simplifies most without failing the meaning gates (14 configs, 90 passages) |
| [20261110-ensemble-v2](20261110-ensemble-v2/README.md) | Adds Chhoeng's passive and phrase stages, interactions and ablations; picks the November 10 winner |
| [20261116-testset-v3](20261116-testset-v3/README.md) | Test set v3's protocol and dev split: the November 10 winner scored on new text (the test split stays locked) |
| [20261116-param-sweeps](20261116-param-sweeps/README.md) | Sweeps stage settings on the dev split and picks the finalists, including F2 |
| [20261116-locked-test](20261116-locked-test/README.md) | The one-shot run on the locked test split: F2 beats the incumbent; F1 is not confirmed |
| [20261116-paper-run](20261116-paper-run/README.md) | One whole research paper through the winner and two rejected variants, sentence by sentence |
| [20261117-nli-calibration](20261117-nli-calibration/README.md) | Is the NLI meaning test too strict for word swaps? Checked against human judgments |
| [20261118-human-swap-marks](20261118-human-swap-marks/README.md) | Joshua's blind marks on 60 word swaps (held out from all training and tuning) |
| [20261118-swap-window-veto](20261118-swap-window-veto/README.md) | A per-swap window veto for word swaps; it did not make words beat F2 |
| [20261118-learned-words](20261118-learned-words/README.md) | The trained word stage over 26 rounds, ending in arm p50 |
| [20261122-structure-v2](20261122-structure-v2/README.md) | Rule-based structure operations beyond splitting (passive to active, appositives, fronted clauses), rated blind |
| [20261123-structure-v4](20261123-structure-v4/README.md) | Structure v4: coordinated passives and nominalization to verb |
| [20261123-default-on](20261123-default-on/README.md) | The switch to the current default pipeline and its dev check |
| [20261123-teammate-sentences](20261123-teammate-sentences/README.md) | The default pipeline on Chhoeng's political science and business sentences |
| [20261130-cs-sentences](20261130-cs-sentences/README.md) | The default pipeline on Kea-Roy's 100 computer science sentences |
