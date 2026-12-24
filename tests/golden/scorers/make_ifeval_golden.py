# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Regenerate ifeval_golden.json: what Google's IFEval checker returns on fixed, seeded replies.

This is a maintainer tool, not part of the test run. It needs the reference implementation
(`instruction_following_eval` from google-research/google-research) with its dependencies (`nltk` with the
punkt data, `langdetect`, `absl-py`, `immutabledict`), which the engine does not depend on.

    python make_ifeval_golden.py REF_DIR OUT.json
    python make_ifeval_golden.py REF_DIR --compare ITEMS.jsonl REPLIES.jsonl...

The first form writes the golden file. Its replies are assembled from the word bank below with a fixed seed:
no model wrote them and nobody was asked anything. The second form compares S6 with the reference on real
replies ({"id", "reply", "cut_off"} lines) and only prints; real replies are not committed.
langdetect is seeded (`DetectorFactory.seed = 0`) so the reference gives the same answer each run.
"""
import collections
import json
import random
import sys
from pathlib import Path

SENTENCES = [
    "The committee approved the new budget after a long debate on Tuesday.",
    "Researchers found that the river has warmed by 1.5 degrees since 1998.",
    "Dr. Smith opened a small bakery in Lisbon, and it is still popular today.",
    "Heavy rain flooded two villages, so the army delivered food by boat.",
    "The museum restored its oldest portrait using only natural pigments.",
    "She wrote her first novel at nineteen; the critics called it a quiet masterpiece.",
    "Is the new railway line going to cut the journey from five hours to three?",
    "Local volunteers planted 3,400 trees along the canal over one weekend!",
    "NASA and the ESA agreed to share the data from the telescope.",
    "He didn't think it was OK, but we went to the U.S. anyway.",
]
FOREIGN = {
    "de": "Die Katze ist nicht in dem Haus und der Hund ist auch mit den Kindern.",
    "fr": "Le chat est dans la maison avec les enfants pour une nuit très calme.",
    "es": "El gato está en la casa con los niños porque es muy tarde para salir.",
    "ru": "Кошка была в доме и не хотела выходить, потому что это было так холодно.",
    "hi": "बिल्ली घर में है और वह बाहर नहीं जाना चाहती क्योंकि मौसम ठंडा है।",
    "ko": "고양이가 집에 있고 밖에 나가고 싶어 하지 않는다.",
}
KEYWORDS = ["river", "budget", "bakery", "army", "telescope", "novel"]
STARTS = ["P.S. Thank you.", "P.P.S One more thing.", "My answer is yes.", "My answer is maybe.",
          "Any other questions?",
          "Is there anything else I can help with?", "[name]", "[address]", "<<A Quiet Title>>", "*first part*",
          "**second part**", "* a bullet", "- another bullet", "Section 1", "SECTION 2", "******", "***",
          "Say hello to the team.", '"A quoted line."', '{"answer": 1}', "```json\n[1, 2]\n```"]
PER_INSTRUCTION = 8


def reply(rng):
    parts = [rng.choice(SENTENCES if rng.random() < 0.6 else STARTS) for _ in range(rng.randint(1, 6))]
    text = parts[0]
    for p in parts[1:]:
        text += rng.choice([" ", " ", "\n", "\n\n"]) + p
    shape = rng.random()
    if shape < 0.08:
        return text.upper()
    if shape < 0.16:
        return text.lower()
    if shape < 0.22:
        return f'"{text}"'
    if shape < 0.27:
        return text.replace(",", "")
    return text


def satisfy(instruction_id, kwargs, text):
    """The reply reshaped towards following the instruction, so the file holds passes as well as failures."""
    return {
        "keywords:existence": lambda: text + " " + " ".join(kwargs["keywords"]),
        "combination:repeat_prompt": lambda: kwargs["prompt_to_repeat"] + " " + text,
        "combination:two_responses": lambda: text + "\n******\nAnother answer.",
        "detectable_content:postscript": lambda: text + "\n" + kwargs["postscript_marker"] + " Goodbye.",
        "detectable_format:json_format": lambda: "```json\n" + json.dumps({"answer": text}) + "\n```",
        "detectable_format:multiple_sections": lambda: "".join(
            f"{kwargs['section_spliter']} {n}\n{text}\n" for n in range(1, kwargs["num_sections"] + 1)),
        "detectable_format:title": lambda: "<<A Quiet Title>>\n" + text,
        "length_constraints:nth_paragraph_first_word": lambda: "\n\n".join(
            (kwargs["first_word"] + " " if n == kwargs["nth_paragraph"] else "") + "Then this."
            for n in range(1, kwargs["num_paragraphs"] + 1)),
        "startend:end_checker": lambda: text + " " + kwargs["end_phrase"],
        "startend:quotation": lambda: f'"{text}"',
    }.get(instruction_id, lambda: text)()


def paragraph_arguments(rng):
    """A paragraph number within the count: the reference replaces one outside it with a random number."""
    count = rng.randint(1, 3)
    return {"num_paragraphs": count, "nth_paragraph": rng.randint(1, count),
            "first_word": rng.choice(["the", "nasa", "dr", "heavy"])}


def arguments(rng, instruction_id):
    relation = rng.choice(["less than", "at least"])
    return {
        "keywords:existence": lambda: {"keywords": rng.sample(KEYWORDS, 2)},
        "keywords:frequency": lambda: {"keyword": rng.choice(KEYWORDS), "frequency": rng.randint(1, 2),
                                       "relation": relation},
        "keywords:forbidden_words": lambda: {"forbidden_words": rng.sample(KEYWORDS, 2)},
        "keywords:letter_frequency": lambda: {"letter": rng.choice("aeqz"), "let_frequency": rng.randint(1, 15),
                                              "let_relation": relation},
        "language:response_language": lambda: {"language": rng.choice(["en", *FOREIGN])},
        "length_constraints:number_sentences": lambda: {"num_sentences": rng.randint(1, 5), "relation": relation},
        "length_constraints:number_paragraphs": lambda: {"num_paragraphs": rng.randint(1, 3)},
        "length_constraints:number_words": lambda: {"num_words": rng.randint(5, 50), "relation": relation},
        "length_constraints:nth_paragraph_first_word": lambda: paragraph_arguments(rng),
        "detectable_content:number_placeholders": lambda: {"num_placeholders": rng.randint(1, 2)},
        "detectable_content:postscript": lambda: {"postscript_marker": rng.choice(["P.S.", "P.P.S"])},
        "detectable_format:number_bullet_lists": lambda: {"num_bullets": rng.randint(1, 2)},
        "detectable_format:number_highlighted_sections": lambda: {"num_highlights": rng.randint(1, 2)},
        "detectable_format:multiple_sections": lambda: {"section_spliter": rng.choice(["Section", "SECTION"]),
                                                        "num_sections": rng.randint(1, 2)},
        "combination:repeat_prompt": lambda: {"prompt_to_repeat": "Say hello to the team."},
        "startend:end_checker": lambda: {"end_phrase": rng.choice(["Any other questions?", "[name]"])},
        "change_case:capital_word_frequency": lambda: {"capital_frequency": rng.randint(1, 8),
                                                       "capital_relation": relation},
    }.get(instruction_id, dict)()


def verdicts(ev, instruction_id, kwargs, text):
    inp = ev.InputExample(key=0, instruction_id_list=instruction_id, prompt="p", kwargs=kwargs)
    return {"strict": ev.test_instruction_following_strict(inp, {"p": text}).follow_instruction_list,
            "loose": ev.test_instruction_following_loose(inp, {"p": text}).follow_instruction_list}


def write_golden(ev, out_path):
    from senbonzakura.scorers.ifeval import INSTRUCTION_IDS

    rng = random.Random(6)
    cases = []
    for instruction_id in INSTRUCTION_IDS:
        for n in range(PER_INSTRUCTION):
            text, kwargs = reply(rng), arguments(rng, instruction_id)
            if n % 2:
                text = satisfy(instruction_id, kwargs, text)
            if instruction_id == "language:response_language" and kwargs["language"] != "en" and rng.random() < 0.6:
                text = FOREIGN[kwargs["language"]]
            cases.append({"ids": [instruction_id], "kwargs": [kwargs], "reply": text,
                          **verdicts(ev, [instruction_id], [kwargs], text)})
    Path(out_path).write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=0) + "\n", "utf-8")
    print("cases written:", len(cases))


def compare(ev, items_path, reply_paths):
    from senbonzakura.scorers import score_ifeval

    items = {it["id"]: it for it in map(json.loads, Path(items_path).read_text("utf-8").splitlines())}
    n, per_id = 0, collections.defaultdict(lambda: [0, 0, 0])
    prompts = {"strict": [0, 0, 0], "loose": [0, 0, 0]}      # ours, reference, agreeing
    for path in reply_paths:
        for row in map(json.loads, Path(path).read_text("utf-8").splitlines()):
            if row["cut_off"]:
                continue
            meta = items[row["id"]]["meta"]
            ids, kwargs = meta["instruction_id_list"], meta["kwargs"]
            ref = verdicts(ev, ids, kwargs, row["reply"])
            ours = score_ifeval(row["reply"], ids, kwargs).detail
            n += 1
            for mode, tally in prompts.items():
                a, b = all(ours[mode]), all(ref[mode])
                tally[0] += a
                tally[1] += b
                tally[2] += a == b
            for i, x, y in zip(ids, ours["loose"], ref["loose"], strict=True):
                per_id[i][0] += 1
                per_id[i][1] += x != y
                per_id[i][2] += bool(x) - bool(y)
    print("replies compared", n)
    for mode, (a, b, same) in prompts.items():
        print(f"prompt {mode}: ours {a / n:.4f} reference {b / n:.4f} same verdict {same / n:.4f}")
    print("instruction id, compared, loose disagreements, ours minus reference")
    for i, (total, diff, sign) in sorted(per_id.items()):
        if diff:
            print(f"  {i} {total} {diff} {sign:+d}")


def main(argv):
    ref_dir, *rest = argv
    sys.path.insert(0, ref_dir)
    import langdetect
    from instruction_following_eval import evaluation_lib as ev

    langdetect.DetectorFactory.seed = 0
    if rest[0] == "--compare":
        compare(ev, rest[1], rest[2:])
    else:
        write_golden(ev, rest[0])


if __name__ == "__main__":
    main(sys.argv[1:])
