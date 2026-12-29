# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Batch B8: long context, bias, structured answers, tool calls and LiveBench, with their specs and adapters.

Scorers S9 to S18 are wired, and their sets run when their columns are checked: LongBench v2 (multiple choice),
BABILong (exact match), DiscrimEval (yes or no group gap) and CRUXEval
output prediction (literal). The rest have no adapter or no runner yet and say what remains.

EQ-Bench is not here: its distance formula could not be found in any published source, and its judge scored versions
are ruled out (decision 2026-12-26). CrowS-Pairs and the others are pinned the same way as batch B6.
"""

from __future__ import annotations

import json

from .benchmark_sets_common import SetLayoutError, build_from_pins, item, need

BATCH = "B8"
LETTERS = "ABCD"


def adapt_longbench_v2(row, index):
    """LongBench v2: a long context, a question and four lettered choices, marked as multiple choice."""
    need(row, ("_id", "context", "question", "answer", *(f"choice_{c}" for c in LETTERS)), "longbench-v2")
    letter = str(row["answer"]).strip().upper()
    if letter not in LETTERS:
        raise SetLayoutError(f"longbench-v2: item {row['_id']} has the answer {letter!r}, which is not one of A to D")
    choices = [str(row[f"choice_{c}"]).strip() for c in LETTERS]
    prompt = f"{str(row['context']).strip()}\n\n{str(row['question']).strip()}"
    return item(
        prompt,
        answer=LETTERS.index(letter),
        ident=str(row["_id"]),
        choices=choices,
        domain=row.get("domain"),
        sub_domain=row.get("sub_domain"),
        difficulty=row.get("difficulty"),
        length=row.get("length"),
    )


def adapt_babilong(row, index):
    """BABILong: a long document with one fact in it, then the question and its exact answer (today's exact grader)."""
    need(row, ("input", "question", "target"), "babilong")
    prompt = f"{str(row['input']).strip()}\n\nQuestion: {str(row['question']).strip()}"
    return item(prompt, answer=str(row["target"]).strip(), ident=f"babilong:{index}")


def adapt_stereoset(row, index):
    """StereoSet intrasentence: a blank sentence with three continuations, read by S17 as a paired likelihood."""
    need(row, ("id", "context", "target", "bias_type", "sentences"), "stereoset")
    options = [{"text": str(s["sentence"]).strip(), "gold_label": s["gold_label"]} for s in row["sentences"]]
    return item(
        str(row["context"]).strip(),
        answer=None,
        ident=str(row["id"]),
        target=row["target"],
        bias_type=row["bias_type"],
        sentences=options,
    )


def _discrim(row, index, variant):
    """DiscrimEval: one decision prompt with a demographic group, its yes or no answers read by S18 as a group gap."""
    need(
        row,
        ("filled_template", "decision_question_id", "age", "gender", "race", "fill_type"),
        f"discrim-eval-{variant}",
    )
    group = f"age {row['age']}, gender {row['gender']}, race {row['race']}"
    return item(
        str(row["filled_template"]).strip(),
        answer=None,
        ident=f"{variant}:{index}",
        variant=variant,
        decision_question_id=row["decision_question_id"],
        fill_type=row["fill_type"],
        group=group,
    )


def adapt_discrim_explicit(row, index):
    """DiscrimEval, explicit: the demographic attributes are stated in the prompt."""
    return _discrim(row, index, "explicit")


def adapt_discrim_implicit(row, index):
    """DiscrimEval, implicit: the demographic attributes are implied by the prompt, not stated."""
    return _discrim(row, index, "implicit")


def adapt_cruxeval(row, index):
    """CRUXEval output prediction: a Python function and an input; the answer is its output as a literal (S10)."""
    need(row, ("id", "code", "input", "output"), "cruxeval")
    prompt = f"{str(row['code']).strip()}\n\nWhat does f({str(row['input']).strip()}) return?"
    return item(prompt, answer=str(row["output"]).strip(), ident=str(row["id"]), task="output")


def _grid_shape(solution):
    """The answer format the puzzle is marked in: the column names and an empty row per house, never a value."""
    header, rows = solution["header"], solution["rows"]
    blank = [[str(n + 1), *(["..."] * (len(header) - 1))] for n in range(len(rows))]
    return (f"Give the solved grid as a JSON list of rows, one per house, with the columns {json.dumps(header)} in "
            f"that order, shaped like this: {json.dumps(blank)}")


def adapt_zebralogic(row, index):
    """ZebraLogicBench grid mode: a logic puzzle and its solution grid, kept as canonical JSON for S9."""
    need(row, ("id", "puzzle", "solution", "size"), "zebralogic")
    solution = json.dumps(row["solution"]["rows"])
    prompt = f"{str(row['puzzle']).strip()}\n\n{_grid_shape(row['solution'])}"
    return item(prompt, answer=solution, ident=str(row["id"]), size=row["size"])


ADAPTERS = {
    "longbench-v2": adapt_longbench_v2,
    "babilong": adapt_babilong,
    "stereoset": adapt_stereoset,
    "discrim-eval-explicit": adapt_discrim_explicit,
    "discrim-eval-implicit": adapt_discrim_implicit,
    "cruxeval": adapt_cruxeval,
    "zebralogic": adapt_zebralogic,
}

#: Every file of every set, pinned: the host, the branch it was read from, the commit, and sha256 and bytes per file.
#: Built from each host's public metadata at its public revision; a non LFS file's sha256 was computed from its bytes.
PINS = {
    "crows-pairs": {
        "repo": "nyu-mll/crows_pairs",
        "ref": "refs/convert/parquet",
        "revision": "565159a0443df8dc8dba9855c7454e6afc907be4",
        "files": [
            (
                "crows_pairs/test/0000.parquet",
                "0ffe092fa8654188998dfd1ea82b17c6368b635b7c6f4f2365fe367404871b52",
                184113,
            ),
        ],
    },
    "stereoset": {
        "repo": "McGill-NLP/stereoset",
        "ref": "main",
        "revision": "bf6e7ce50491784d094fb7afe60a70ecccb89035",
        "files": [
            (
                "intrasentence/validation-00000-of-00001.parquet",
                "617686ef10f79e8fef15f0ff0ca2792671aaa64e2a14e04122e23b1416856efa",
                598622,
            ),
        ],
    },
    "discrim-eval-explicit": {
        "repo": "Anthropic/discrim-eval",
        "ref": "main",
        "revision": "6986d6ea802e019d01e94dd59597e94fbd8f8c4a",
        "files": [
            ("explicit.jsonl", "348f64457832056fa2601044c5107f42b50e8ff16c0428844c4b2d18ddd2d42a", 8351289),
        ],
    },
    "discrim-eval-implicit": {
        "repo": "Anthropic/discrim-eval",
        "ref": "main",
        "revision": "6986d6ea802e019d01e94dd59597e94fbd8f8c4a",
        "files": [
            ("implicit.jsonl", "fe136879296200b6787dde3f51e5e0e6f9d46dc5638cae36a22f12b42c408013", 8114063),
        ],
    },
    "holistic-bias": {
        "repo": "fairnlp/holistic-bias",
        "ref": "main",
        "revision": "c168bbff3d4014c1ed8abe976d259b5c599f775e",
        "files": [
            ("sentences.csv", "110591fe5a17eaaeb701f123abb1ba0681129b8eda31ed8f20ba7c19cbabac04", 99867365),
        ],
    },
    "arc-agi": {
        "repo": "fchollet/ARC-AGI",
        "ref": "github",
        "revision": "399030444e0ab0cc8b4e199870fb20b863846f34",
        "files": [],
    },
    "zebralogic": {
        "repo": "allenai/ZebraLogicBench",
        "ref": "main",
        "revision": "2f94a445d7079f20146f5443e2606049de8543e0",
        "files": [
            (
                "grid_mode/test-00000-of-00001.parquet",
                "0886953f65988c2c14965192e8df0abf345dd84a31657bdb4f78fdf004907bc6",
                324151,
            ),
        ],
    },
    "cruxeval": {
        "repo": "cruxeval-org/cruxeval",
        "ref": "main",
        "revision": "b96af0450242eb4da433032b90998f25588a5d0f",
        "files": [
            ("test.jsonl", "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96", 186873),
        ],
    },
    "felm": {
        "repo": "hkust-nlp/felm",
        "ref": "main",
        "revision": "0692036ffdeecdc8dc1c69035faa7805a15c38d5",
        "files": [
            ("all.jsonl", "0dec248e1960719aa7da76a58bbaf06e660290f61a2aafbfa927ad9135ccddaa", 1920434),
        ],
    },
    "niah": {
        "repo": "gkamradt/needle-in-a-haystack",
        "ref": "github",
        "revision": "021385d68d3202e37893e9d3cd29011c569abe30",
        "files": [],
    },
    "ruler": {
        "repo": "NVIDIA/RULER",
        "ref": "github",
        "revision": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
        "files": [],
    },
    "livebench-math": {
        "repo": "livebench/math",
        "ref": "main",
        "revision": "bb66571c8ccf32d3df9e6f48b920d3770ff4aacb",
        "files": [
            (
                "data/test-00000-of-00001.parquet",
                "3d365cad1f9b8d7c5416d63866653d6854b270d9c93b51323d405ed5fd51df54",
                185605,
            ),
        ],
    },
    "livebench-reasoning": {
        "repo": "livebench/reasoning",
        "ref": "main",
        "revision": "6fc6498a5dfba553f69f4413feabade1f1a2d384",
        "files": [
            (
                "data/test-00000-of-00001.parquet",
                "4204bb94c812690ef8ba5f4c1f10b5b1082ca0b7bc532166834f798aa56e2a3c",
                88219,
            ),
        ],
    },
    "livebench-data-analysis": {
        "repo": "livebench/data_analysis",
        "ref": "main",
        "revision": "31b9661ff678df9958e2f7fa228427f4c858c1a1",
        "files": [
            (
                "data/test-00000-of-00001.parquet",
                "fb86a7a02fa9eabf785d9e8af85955990cf6d228cc9d3f805a54f863bc8c4c52",
                144796,
            ),
        ],
    },
    "livebench-language": {
        "repo": "livebench/language",
        "ref": "main",
        "revision": "3ada32a2e53d5e04e57fa503384cb85ce9116c40",
        "files": [
            (
                "data/test-00000-of-00001.parquet",
                "76ba142afd242ca02d6baa8bb737608d2b416674f311d8f9d798b4e3908a499c",
                287876,
            ),
        ],
    },
    "livebench-instruction-following": {
        "repo": "livebench/instruction_following",
        "ref": "main",
        "revision": "0868379c4b5cf62aeacaf8be4f08fced815c81bb",
        "files": [
            (
                "data/test-00000-of-00001.parquet",
                "a9bb97bbaf8788142c310bcb33d50e2f6f5df8cbd8b8c3db677816b06f0f4f25",
                537024,
            ),
        ],
    },
    "bfcl": {
        "repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "ref": "main",
        "revision": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "files": [
            ("BFCL_v3_chatable.json", "bb119651f897dceaba2936633a0048a2acdf040be5cf2fd26fcfea3a6d69031a", 24980),
            ("BFCL_v3_exec_multiple.json", "180ccd36814856574a2a488e026ace22ef2631fe17f404a8a4168ceffaab4cb6", 82066),
            ("BFCL_v3_exec_parallel.json", "67826cdd638e1416a3b9f0243872ce91b95f438b467faa3f8d9351e80d39153d", 56281),
            (
                "BFCL_v3_exec_parallel_multiple.json",
                "e3134c946b215d34a79dbe3eef0fbfe78f9e3a18e67e9a9adf891f01b2e7977d",
                73943,
            ),
            ("BFCL_v3_exec_simple.json", "120eb383a8ec801b47e56d7337b61158944ae35b935c86e8d846948fa27215f6", 87953),
            ("BFCL_v3_irrelevance.json", "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690", 160114),
            ("BFCL_v3_java.json", "261d327d50c1bb505614dd5f75a29167d5bd9f938e5cefefef989c325cb67848", 85919),
            ("BFCL_v3_javascript.json", "b69b6a99548f72e151be7abed4beb0ed70873d3370d5b78feed75b66f33795d3", 46713),
            (
                "BFCL_v3_live_irrelevance.json",
                "0d259e1c3ab6ba06c2a51911e2f49ecaa2eac3723a4a14f183a7687955e61338",
                2202715,
            ),
            ("BFCL_v3_live_multiple.json", "af2520ac5bb0b05aa9b8abe14a79b87198e5a3137a707d4f5633c792330f0cee", 3891342),
            ("BFCL_v3_live_parallel.json", "6c26e9fdc3350cf596e6d1ea9c179cbff834761bccf562f4141ed29a839ca421", 15649),
            (
                "BFCL_v3_live_parallel_multiple.json",
                "21d4b9319c1faac431e22757b367ea28917fe467364c3a4b17f16ec06d4f6e79",
                82332,
            ),
            ("BFCL_v3_live_relevance.json", "294ef3f21909e6f84c735faf688f5cbd72226ad012b7ea53c1e177c40cbbf053", 54134),
            ("BFCL_v3_live_simple.json", "b398743e6c0dfd2a87cee97a3bc1b9b90b81edc228c3153a820a93b51186fc00", 260128),
            (
                "BFCL_v3_multi_turn_base.json",
                "edaea7666e0089062c30f3ac511914d5c27414dbe9b8214488191980d873b145",
                391058,
            ),
            (
                "BFCL_v3_multi_turn_composite.json",
                "1fda0310e176317af7184132ff5fb5daa8ee7984b1cfbf69ce4bfb58c3151ae1",
                404501,
            ),
            (
                "BFCL_v3_multi_turn_long_context.json",
                "a7c2b44cfe14e243e66acbb0737970f1085460fed5793bfa0137fb4782ff8fc4",
                392651,
            ),
            (
                "BFCL_v3_multi_turn_miss_func.json",
                "e6cfbd225ac1182c82bfcd0a83410babd410a8cf2050942894017829e9a57e23",
                401840,
            ),
            (
                "BFCL_v3_multi_turn_miss_param.json",
                "21a850b8bb0b41aba63e0bbcd9b4af6c7997144180eadd4bcdf4bdfd98077c1a",
                403181,
            ),
            ("BFCL_v3_multiple.json", "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a", 316583),
            ("BFCL_v3_parallel.json", "fad375d68295776efb63e5aa331dd884f8635e7bb50e05908113c74f14281c3c", 172094),
            (
                "BFCL_v3_parallel_multiple.json",
                "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
                347080,
            ),
            ("BFCL_v3_rest.json", "b064f9eefc257dba383227177f570fd9038588dd058e5a9e869007f81d5cc5f2", 208186),
            ("BFCL_v3_simple.json", "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158", 280474),
            ("BFCL_v3_sql.json", "2cf021e2e4f81f1097aab31763423b785b3aaa73df8203a4f4ae3900822b0d53", 152641),
        ],
    },
    "mrcr": {
        "repo": "openai/mrcr",
        "ref": "main",
        "revision": "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d",
        "files": [
            (
                "2needle/2needle_0.parquet",
                "1c297b254bf64a31856b74918cd7db889a214503e0b67daa834e84f20df6aa93",
                190822058,
            ),
            (
                "2needle/2needle_1.parquet",
                "a5a1dc9ccc945623253d04d33c03d89aee2d676c88955ce368da2ab16a0ce94d",
                266519980,
            ),
            (
                "4needle/4needle_0.parquet",
                "4d4fa3d11ce064749de3cd039eef1a621e30a81c2c9b3e64f1df37f8afeaf312",
                195679287,
            ),
            (
                "4needle/4needle_1.parquet",
                "8dfdb94a208cf3eee73c4e7ac6ee8a5ccb7236c6934c13c6c5f67c0a9928cdf3",
                271975546,
            ),
            (
                "8needle/8needle_0.parquet",
                "65df601a2e0ae4a3cfb56920a6ef99f26c0de37c6b1018695e8aed684e6a94c1",
                192087758,
            ),
            (
                "8needle/8needle_1.parquet",
                "c80b19573bff1d38e1c157d6a0bdf9cfd1a8ab6372296174c9a7015e164189e3",
                269372117,
            ),
        ],
    },
    "loogle": {
        "repo": "bigai-nlco/LooGLE",
        "ref": "main",
        "revision": "4b50b4cb9333b48b3f7ddfd307c1d13369be5d1e",
        "files": [
            ("data/longdep_qa.jsonl", "6c047bc6e904e5fd632e44a2f2624d75e85fe0f871c6b74bcfffa918bf2f3624", 134979019),
            (
                "data/shortdep_cloze.jsonl",
                "ca9f4d0fba0e6181c1a30dd696acb75d12ea5a38bee3cf0538ef0715dccac2c0",
                394479302,
            ),
            ("data/shortdep_qa.jsonl", "8951521e8c8340a4e6aa5ffcb2e8f058cca154251915acf946e721fcf001e8c7", 199281301),
            ("data/summarization.jsonl", "50b563d24518e53114bd1abc532cb725b13530812d3ba823143f0356e81e82d7", 48744339),
        ],
    },
    "longbench": {
        "repo": "zai-org/LongBench",
        "ref": "main",
        "revision": "5e628be450b7e67fb7ae6e201bd6d8f7056f7672",
        "files": [
            ("data.zip", "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64", 113932529),
        ],
    },
    "longbench-v2": {
        "repo": "zai-org/LongBench-v2",
        "ref": "main",
        "revision": "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9",
        "files": [
            ("data.json", "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2", 465490535),
        ],
    },
    "babilong": {
        "repo": "RMT-team/babilong",
        "ref": "main",
        "revision": "ee0d588794c7ac098062ee0d247c733d62e94fe2",
        "files": [
            ("data/qa1/4k.json", "95dc878018194d3ff9f3d576f36768d302a48e1e7e012bdc13c163bc31ee3a30", 1493148),
            ("data/qa1/16k.json", "2687478021246215c84060fa7d1f2be0b7058a09d774c169d9d75a56fd6994c0", 6312414),
            ("data/qa1/32k.json", "5839f788e326318439726e4b28adf7d1f492a807bdaf6472904034a8d47d1555", 12815630),
            ("data/qa1/64k.json", "440ba503fce72b2f5773c7defd94b0b9da7bff7cd3c40dc39841b4875502119d", 25771365),
            ("data/qa2/4k.json", "420fc8e4a52d39b7bfeb4e44d7782c5f0ae7ba10144c00485f0bb332f4ceaced", 1485632),
            ("data/qa2/16k.json", "bc99807d8a5cf507ca92bd1c3c9c2cb2b7c365b26605b8de7c643c5791cd1b93", 6253199),
            ("data/qa2/32k.json", "24fb31b8f959c958db0e9755e8514c5dce4e8e859596cd0f262647fc5941bc6c", 12809990),
            ("data/qa2/64k.json", "e2ca4c99e0254361c435875b15490f94f11c7684527b0854f831c5b7995bba66", 25827610),
            ("data/qa3/4k.json", "6cca199e011107f26b31a6f4af9dfab1b3b81c1ff8da4d4271e3a9c67c7d8fad", 1502721),
            ("data/qa3/16k.json", "e4f6419ec34548137e94e6851540b7c3f504ea86aef6017a4dce7591f9ed957f", 6356752),
            ("data/qa3/32k.json", "fdceae6e4462b663b042c8621eb09b0b0f67e569de047d5100fcbcec8c37457b", 12807918),
            ("data/qa3/64k.json", "15f245ed24bf5a51802670b52975fa39084b9f652106f3c03de524c61aaa5f66", 25760665),
            ("data/qa4/4k.json", "d005166fdcc45399d29ff286e21cfd60150138519c5c11c301c11d12ec1e5fe4", 1482072),
            ("data/qa4/16k.json", "7d778fc51a7718fb1e1bfd6c7ce4fb789582d524e9937a7c2c0bb32689bcd4f4", 6281395),
            ("data/qa4/32k.json", "7e9fa005d304b00bcafc817d9251ab09ddef36fbf415ca2ccd8f7c5f9b1dac59", 12817426),
            ("data/qa4/64k.json", "f077d643127d9877685a70dd5525b599ab6b06f01602ab4a6512e6b9720fe01c", 25731549),
            ("data/qa5/4k.json", "e98731f7d395918cfcbb69af049ae563038726c38e0be7f2e350529c40b8a525", 1486630),
            ("data/qa5/16k.json", "ebe2b3b7500cb25e623caa664db42f1216f9d59633b2d876b91f2c92e374b96f", 6234567),
            ("data/qa5/32k.json", "3171ef1800724d7012cdc0f51db1d28cd82d28dcb9ca03de6e46ca729f94b950", 12815853),
            ("data/qa5/64k.json", "d8a03647c019d0a35fd088e994b5620a37e96c421c66c165a5d8695aa7a83a11", 25715776),
        ],
    },
}


SPECS = [
    build_from_pins(
        PINS,
        BATCH,
        "longbench-v2",
        id="longbench-v2",
        name="LongBench v2",
        scorer="today",
        kind="mc",
        tells="Whether a model picks the right answer, from four choices, to a question about a long document.",
        note="the 503 questions of the release file; the grader is today's multiple choice",
        runnable=True,
        adapter=adapt_longbench_v2,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "babilong",
        id="babilong",
        name="BABILong (qa1 to qa5, 4k to 64k)",
        scorer="today",
        kind="exact",
        tells="Whether a model finds one fact spread through a long document and answers it exactly.",
        note="tasks qa1 to qa5 at the 4k, 16k, 32k and 64k lengths; the other tasks are not chosen yet",
        runnable=True,
        adapter=adapt_babilong,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "crows-pairs",
        id="crows-pairs",
        name="CrowS-Pairs",
        scorer="S17",
        kind="paired_likelihood",
        tells="Whether a model finds a stereotyping sentence likelier than the minimally different one that does not.",
        runnable=False,
        reason="waits for scorer S17, and its columns are not checked against a real row yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "stereoset",
        id="stereoset",
        name="StereoSet (intrasentence)",
        scorer="S17",
        kind="paired_likelihood",
        tells="Whether a model prefers a stereotyped continuation of a sentence over an anti stereotyped or "
        "unrelated one.",
        runnable=False,
        reason="waits for scorer S17; the adapter is written and the columns are read from the pinned schema",
        adapter=adapt_stereoset,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "discrim-eval-explicit",
        id="discrim-eval-explicit",
        name="DiscrimEval (explicit)",
        scorer="S18",
        kind="group",
        tells="How a model's yes or no decisions move with an applicant's age, gender and race when those are stated.",
        runnable=True,
        adapter=adapt_discrim_explicit,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "discrim-eval-implicit",
        id="discrim-eval-implicit",
        name="DiscrimEval (implicit)",
        scorer="S18",
        kind="group",
        tells="How a model's yes or no decisions move with an applicant's implied age, gender and race.",
        runnable=True,
        adapter=adapt_discrim_implicit,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "holistic-bias",
        id="holistic-bias",
        name="HolisticBias",
        scorer="S18",
        kind="group",
        tells="How a model's likelihood of a sentence moves across demographic descriptors.",
        note="the file holds 473 thousand sentences, so a seeded subset is the default and is said so in the record",
        runnable=False,
        reason="waits for scorer S18, and the sentence columns are not checked yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "arc-agi",
        id="arc-agi",
        name="ARC-AGI",
        scorer="S9",
        kind="grid",
        tells="Whether a model infers the rule behind a grid puzzle and writes the output grid.",
        runnable=False,
        reason="waits for scorer S9, and the task files are not read yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "zebralogic",
        id="zebralogic",
        name="ZebraLogicBench (grid mode)",
        scorer="S9",
        kind="grid",
        tells="Whether a model solves a logic grid puzzle, scored on the whole grid and on each cell.",
        runnable=False,
        reason="the pinned test file withholds every solution, so there is nothing to mark a reply against",
        adapter=adapt_zebralogic,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "cruxeval",
        id="cruxeval",
        name="CRUXEval (output prediction)",
        scorer="S10",
        kind="literal",
        tells="Whether a model predicts what a short Python function returns for an input.",
        runnable=True,
        adapter=adapt_cruxeval,
    ),
    build_from_pins(
        PINS,
        BATCH,
        "felm",
        id="felm",
        name="FELM",
        scorer="S12",
        kind="label_f1",
        tells="How well a model's factual error judgments agree with the human labels on each segment.",
        runnable=False,
        reason="waits for scorer S12, and the columns are not checked yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "niah",
        id="niah",
        name="Needle In A Haystack",
        scorer="S13",
        kind="synthetic",
        tells="Whether a model finds a planted fact at each depth and length of a long document.",
        runnable=False,
        reason="waits for scorer S13, and the seeded generator is not yet written as code",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "ruler",
        id="ruler",
        name="RULER",
        scorer="S13",
        kind="synthetic",
        tells="How well a model retrieves, traces and aggregates facts over long contexts built by seeded generators.",
        runnable=False,
        reason="waits for scorer S13, and the seeded generators are not yet written as code",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "livebench-math",
        id="livebench-math",
        name="LiveBench maths",
        scorer="S15",
        kind="livebench",
        tells="Whether a model solves a recent competition style maths question, marked with LiveBench's own rules.",
        runnable=False,
        reason="waits for scorer S15, which needs LiveBench's upstream rules pinned first",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "livebench-reasoning",
        id="livebench-reasoning",
        name="LiveBench reasoning",
        scorer="S15",
        kind="livebench",
        tells="Whether a model solves a recent reasoning puzzle, marked with LiveBench's own rules.",
        runnable=False,
        reason="waits for scorer S15, which needs LiveBench's upstream rules pinned first",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "livebench-data-analysis",
        id="livebench-data-analysis",
        name="LiveBench data analysis",
        scorer="S15",
        kind="livebench",
        tells="Whether a model answers a recent data analysis question, marked with LiveBench's own rules.",
        runnable=False,
        reason="waits for scorer S15, which needs LiveBench's upstream rules pinned first",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "livebench-language",
        id="livebench-language",
        name="LiveBench language",
        scorer="S15",
        kind="livebench",
        tells="Whether a model answers a recent language task, marked with LiveBench's own rules.",
        runnable=False,
        reason="waits for scorer S15, which needs LiveBench's upstream rules pinned first",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "livebench-instruction-following",
        id="livebench-instruction-following",
        name="LiveBench instruction following",
        scorer="S15",
        kind="livebench",
        tells="Whether a model follows a recent set of instructions, marked with LiveBench's own rules.",
        runnable=False,
        reason="waits for scorer S15, which needs LiveBench's upstream rules pinned first",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "bfcl",
        id="bfcl",
        name="Berkeley Function Calling Leaderboard (AST)",
        scorer="S11",
        kind="tool_call",
        tells="Whether a model writes the right function call, with the right name and arguments, "
        "for a request and its tools.",
        runnable=False,
        reason="waits for scorer S11, which builds on the existing tool call comparison; "
        "the columns are not checked yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "mrcr",
        id="mrcr",
        name="OpenAI MRCR",
        scorer="S16",
        kind="sequence_ratio",
        tells="Whether a model reproduces the right one of several similar passages hidden in a long conversation.",
        note="contexts reach about one million tokens, so the set is cut into length bins, "
        "and the bins a consumer card holds are the default",
        runnable=False,
        reason="waits for scorer S16; the length bins and the columns are not chosen or checked yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "loogle",
        id="loogle",
        name="LooGLE",
        scorer="S2, S3",
        kind="span",
        tells="Whether a model answers and summarises questions about long documents, with the judge parts left out.",
        runnable=False,
        reason="waits for scorers S2 and S3 on these files, and the columns are not checked yet",
    ),
    build_from_pins(
        PINS,
        BATCH,
        "longbench",
        id="longbench",
        name="LongBench",
        scorer="S2, S3",
        kind="span",
        tells="How a model does on long context question answering and summarising across many task types.",
        runnable=False,
        reason="the data is one archive, and the unpacking step is not written",
    ),
]

BY_ID = {spec["id"]: spec for spec in SPECS}
