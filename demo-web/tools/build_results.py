"""Build the demo's Results tab data from local evals/sentence_set.py runs.

    python demo-web/tools/build_results.py papers <state-dir> <inputs.json>... -- cs <state-dir> <inputs.json>... \
        > demo-web/site/public/results.json

Each set is a sentence collection given to us by a teammate: `papers` is
Chhoeng's (`passive/ps_sentences.json` and `passive/b_sentences.json`, arXiv and
NBER abstracts), `cs` is Kea-Roy's (`evals/data/week10_cs_sentences.json` on
`kea-roy/week10-cs-sentences`, arXiv computer science abstracts). All sentences
are public abstract text and are published in input order with each system's
output (null when unchanged), so the page can show each set as one text with
the changes highlighted. For ClearText, `swaps` (word stage) and `structure`
(structure-stage sentences) let the page colour each change by the step that
made it; every other change is a split.
"""

import json
import sys
from pathlib import Path

SETS = {
    "papers": {
        "label": "Politics & business", "by": "Chhoeng", "group": "domain",
        "heading": "{n} sentences from political science and business papers",
        "note": "Sentences collected by Chhoeng from arXiv and NBER papers (100 political science, "
                "100 business), each run on its own.",
    },
    "cs": {
        "label": "Computer science", "by": "Kea-Roy", "group": "subfield",
        "heading": "{n} sentences from computer science papers",
        "note": "Sentences collected by Kea-Roy from {papers} recent arXiv computer science papers "
                "(10 from each of 10 fields), each run on its own.",
    },
}
GROUPS = {
    "political_science": "Political science", "business": "Business",
    "machine_learning": "Machine learning", "natural_language_processing": "Natural language processing",
    "computer_vision": "Computer vision", "systems_and_distributed": "Distributed systems",
    "networks": "Networks", "security_and_cryptography": "Security and cryptography",
    "programming_languages_and_software_engineering": "Programming languages and software engineering",
    "theory_and_algorithms": "Theory and algorithms", "human_computer_interaction": "Human-computer interaction",
    "databases_and_data_management": "Databases and data management",
}
SYSTEMS = {"default": "ClearText", "passive_auto": "Passive converter"}
LEGEND = {
    "default": [("split", "Split sentence", "f2"), ("structure", "Passive to active", "structure"),
                ("words", "Simpler word", "words")],
    "passive_auto": [("structure", "Passive to active", None)],
}


def build_set(key, state, *inputs):
    meta = SETS[key]
    rows = {r["id"]: r for r in map(json.loads, (Path(state) / "rows.jsonl").read_text().splitlines())}
    items = [x for p in inputs for x in json.loads(Path(p).read_text())]
    assert {x["id"] for x in items} == set(rows), f"{key}: run is incomplete"
    summary = json.loads((Path(state) / "summary.json").read_text())["all"]
    assert summary["sentences"] == len(items), f"{key}: summary is stale"

    systems = {}
    for sys_key, name in SYSTEMS.items():
        s = summary["systems"][sys_key]
        steps = s.get("stage_changed", {})
        systems[sys_key] = {
            "name": name, "changed": s["changed"],
            "grade": [round(s["fk_before_changed"], 1), round(s["fk_after_changed"], 1)] if s["changed"] else None,
            "nli": s["nli_mean_changed"], "below080": s["nli_below_080"],
            "legend": [{"kind": k, "label": label, "count": n}
                       for k, label, step in LEGEND[sys_key]
                       if (n := steps[step] if step else s["changed"])]}
        if sys_key == "default":
            systems[sys_key]["lost"] = sum(s["items_lost"].values())

    groups = []
    for x in items:
        r = rows[x["id"]]
        group = GROUPS.get(x[meta["group"]], x[meta["group"]])
        if not groups or groups[-1]["domain"] != group:
            groups.append({"domain": group, "sentences": []})
        d = r["outputs"]["default"]
        swaps, structure = [], []
        for step in d["steps"]:
            if step["changed"] and step["key"] == "words":
                swaps += [[e["word"], e["replacement"]] for e in step["edits"]]
            if step["changed"] and step["key"] == "structure":
                structure += [e["after"] for e in step["edits"]]
        sentence = {"id": x["id"], "title": x["source_title"], "text": r["text"],
                    "out": {k: (r["outputs"][k]["output"] if r["outputs"][k]["changed"] else None)
                            for k in SYSTEMS}}
        if swaps:
            sentence["swaps"] = swaps
        if structure:
            sentence["structure"] = structure
        groups[-1]["sentences"].append(sentence)

    papers = len({x.get("source_doc") or x["source_title"] for x in items})
    return {"key": key, "label": meta["label"], "by": meta["by"], "sentences": len(items),
            "heading": meta["heading"].format(n=len(items)), "note": meta["note"].format(papers=papers),
            "systems": systems, "groups": groups}


def main(argv):
    specs, cur = [], []
    for a in argv:
        if a == "--":
            specs.append(cur)
            cur = []
        else:
            cur.append(a)
    specs.append(cur)
    out = {"sets": [build_set(*spec) for spec in specs if spec]}
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
