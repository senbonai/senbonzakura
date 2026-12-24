# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Regenerate reference_golden.json: what the published scorers return on fixed, seeded inputs.

This is a maintainer tool, not part of the test run. It needs the reference implementations, which the
engine does not depend on: the `rouge-score` and `sacrebleu` packages, and two published scripts
saved next to each other in a folder (`squad_v2.py` from the Hugging Face evaluate repository's copy of
the official SQuAD 2.0 script, and `drop_eval.py` from allenai/allennlp-reading-comprehension).

    python make_reference_golden.py REF_DIR OUT.json

The inputs are built from a small word bank with a fixed seed, so the file is the same every time. The
tests never import the references: they read this file and check our scorers against it.
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

SENTENCES = [
    "The committee approved the new budget after a long debate on Tuesday.",
    "Researchers found that the river, which runs through three countries, has warmed by 1.5 degrees.",
    "In 1998 the company sold 12,500 units; by 2004 it had sold more than 2 million.",
    "An unusually cold winter delayed the harvest of wheat and barley across the northern valleys.",
    "She wrote her first novel at nineteen, and the critics called it a quiet masterpiece.",
    "The bridge was closed for repairs, so traffic was diverted along the old coast road.",
    "Local volunteers planted 3,400 trees along the canal over the course of one weekend.",
    "After the match, the coach said the team had played better than the score suggested.",
    "A small telescope on the roof of the library is open to visitors every clear Friday evening.",
    "The museum's oldest painting, a portrait from 1642, was restored using only natural pigments.",
    "Engineers tested the engine for 400 hours before they were satisfied it would not overheat.",
    "The senator voted against the bill, arguing that it would raise taxes on small farms.",
    "Heavy rain on Sunday flooded two villages, and the army delivered food by boat.",
    "The recipe calls for 250 grams of flour, three eggs, and a pinch of salt.",
    "Scientists believe the comet last passed the sun about 2,000 years ago.",
    "The new railway line will cut the journey between the two cities from 5 hours to 3.",
    "Students at the school raised 8,200 dollars for a clean water project in a distant village.",
    "He moved to Lisbon in 2011, where he opened a bakery that is still popular today.",
    "The report warned that fish stocks in the bay had fallen by 40 percent in a decade.",
    "A fire broke out in the warehouse at midnight, but nobody was hurt.",
    "The festival, held every August, draws about 30,000 visitors to the small mountain town.",
    "Their latest album, recorded in a converted barn, mixes folk songs with electronic beats.",
    "The court ruled that the contract was void because the signature had been forged.",
    "Astronomers discovered a planet roughly twice the size of Earth orbiting a nearby star.",
    "The mayor opened the new library on Monday and thanked the people who had donated books.",
]
SHORT = ["Paris", "the Eiffel Tower", "1,500", "12", "John F. Kennedy", "in 1998", "a quiet masterpiece", "three countries",  # noqa: E501
         "40 percent", "Lisbon", "the old coast road", "5 hours", "2 million", "natural pigments", "the army", "Monday",
         "$8,200", "about 30,000", "forged", "3.5", "The Hague", "an electric guitar", "twenty", "red and blue"]
EXTRA = ["indeed", "reportedly", "however", "in fact", "again", "the", "a", "and", "of", "quickly", "today", "never"]
PUNCT = [".", ",", "!", "?", ";", "'", '"', "-", "(", ")"]


def perturb(rng, text):
    words = text.split()
    for _ in range(rng.randint(0, 3)):
        op = rng.choice(["drop", "swap", "dup", "insert", "case", "punct", "keep"])
        if not words:
            break
        i = rng.randrange(len(words))
        if op == "drop" and len(words) > 1:
            del words[i]
        elif op == "swap" and len(words) > 1:
            j = min(i + 1, len(words) - 1)
            words[i], words[j] = words[j], words[i]
        elif op == "dup":
            words.insert(i, words[i])
        elif op == "insert":
            words.insert(i, rng.choice(EXTRA))
        elif op == "case":
            words[i] = words[i].upper() if rng.random() < 0.5 else words[i].lower()
        elif op == "punct":
            words[i] = words[i] + rng.choice(PUNCT)
    return " ".join(words)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(ref_dir, out_path):
    ref = Path(ref_dir)
    squad = load(ref / "squad_v2.py", "ref_squad")
    drop = load(ref / "drop_eval.py", "ref_drop")
    import sacrebleu
    from rouge_score import rouge_scorer
    from sacrebleu.metrics import CHRF

    rng = random.Random(20261224)
    out = {"sources": {"rouge_score": "rouge-score 0.1.2", "sacrebleu": sacrebleu.__version__,
                       "squad": "official SQuAD 2.0 evaluation script (compute_exact, compute_f1)",
                       "drop": "allenai/allennlp-reading-comprehension drop_eval.get_metrics"}}

    # SQuAD: gold lists and predictions, plain ASCII, no digit punctuation (where our repairs would differ).
    cases = []
    while len(cases) < 220:
        words = rng.choice(SENTENCES).replace(",", "").replace(".", "").replace(";", "").split()
        lo = rng.randrange(len(words) - 2)
        gold_span = " ".join(words[lo:lo + rng.randint(1, 5)])
        golds = [gold_span, *rng.sample([x for x in SHORT if not any(c.isdigit() for c in x)], rng.randint(0, 2))]
        if rng.random() < 0.12:
            golds = []
        base = " ".join(words[max(0, lo - rng.randint(0, 2)):lo + rng.randint(1, 7)])
        pred = perturb(rng, base) if rng.random() < 0.7 else gold_span
        if rng.random() < 0.05:
            pred = ""
        gold_for_ref = [g for g in golds if squad.normalize_answer(g)] or [""]
        em = max(squad.compute_exact(g, pred) for g in gold_for_ref)
        f1 = max(squad.compute_f1(g, pred) for g in gold_for_ref)
        cases.append({"golds": golds, "pred": pred, "exact": em, "f1": f1})
    out["squad"] = cases

    # DROP: span lists and numbers.
    cases = []
    while len(cases) < 220:
        gold = rng.sample(SHORT, rng.choice([1, 1, 1, 2, 3]))
        if rng.random() < 0.6:
            pred = [perturb(rng, g) for g in gold]
        else:
            pred = [perturb(rng, rng.choice(SHORT)) for _ in range(rng.choice([1, 2, 3]))]
        if rng.random() < 0.15:
            pred = [p.replace(",", "") for p in pred]
        em, f1 = drop.get_metrics(pred, gold)
        cases.append({"gold": gold, "pred": pred, "exact": float(em), "f1": float(f1)})
    out["drop"] = cases

    # ROUGE
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    cases = []
    while len(cases) < 220:
        ref_texts = [" ".join(rng.sample(SENTENCES, rng.randint(1, 3)))]
        if rng.random() < 0.3:
            ref_texts.append(perturb(rng, ref_texts[0]))
        pred = perturb(rng, " ".join(rng.sample(SENTENCES, 2)) if rng.random() < 0.4 else ref_texts[0])
        if rng.random() < 0.1:
            pred = pred + " " + pred
        s = sc.score_multi(ref_texts, pred)
        cases.append({"refs": ref_texts, "pred": pred,
                      "scores": {k: {"p": v.precision, "r": v.recall, "f": v.fmeasure} for k, v in s.items()}})
    out["rouge"] = cases

    # chrF and chrF++, segment level and corpus level
    chrfpp, chrf = CHRF(word_order=2), CHRF(word_order=0)
    cases = []
    while len(cases) < 220:
        refs = [rng.choice(SENTENCES)]
        if rng.random() < 0.25:
            refs.append(perturb(rng, refs[0]))
        hyp = perturb(rng, refs[0])
        if rng.random() < 0.05:
            hyp = hyp + " " + hyp
        cases.append({"refs": refs, "hyp": hyp,
                      "chrfpp": chrfpp.sentence_score(hyp, refs).score / 100,
                      "chrf": chrf.sentence_score(hyp, refs).score / 100})
    out["chrf"] = cases
    single = [c for c in cases if len(c["refs"]) == 1]
    out["chrf_corpus"] = {
        "indexes": [cases.index(c) for c in single],
        "chrfpp": CHRF(word_order=2).corpus_score([c["hyp"] for c in single], [[c["refs"][0] for c in single]]).score / 100,  # noqa: E501
        "chrf": CHRF(word_order=0).corpus_score([c["hyp"] for c in single], [[c["refs"][0] for c in single]]).score / 100,  # noqa: E501
    }
    Path(out_path).write_text(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in out.items() if isinstance(v, list)})


if __name__ == "__main__":
    main(*sys.argv[1:3])
