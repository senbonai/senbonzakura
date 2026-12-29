# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""Batch B6, short answers, reading and summaries: the benchmark set specs and their row adapters.

Scorers S1 (alias match), S2 (F1 span), S3 (ROUGE) and S4 (chrF). Each spec pins its source at a full commit id and
names every file by sha256. Adapters take one source row and return one catalogue item; they read only the columns
named in the spec. Sets that already run (NQ, TriviaQA, PopQA, WebQuestions, Chinese SimpleQA, SealQA) are not
repeated here.

A set is `runnable` only when its scorer exists and its adapter is written. The sets whose layout has not been
checked against a real file yet are listed with `runnable=False` and the step that remains, so nothing is guessed.
"""
from __future__ import annotations

from .benchmark_sets_common import build_from_pins, item, need

BATCH = "B6"


def _passage_question(passage, question):
    return f"Passage: {passage}\n\nQuestion: {question}"


def _span_items(row, index, set_id, context="context"):
    """An S2 item: a passage, a question, and every accepted answer. No answer is kept, as `unanswerable`."""
    need(row, (context, "question", "answers"), set_id)
    answers = [str(t).strip() for t in row["answers"]["text"] if str(t).strip()]
    ident = str(row.get("id", index))
    return item(_passage_question(str(row[context]).strip(), str(row["question"]).strip()),
                answer=answers[0] if answers else None, ident=ident, answers=answers, unanswerable=not answers)


def adapt_simpleqa(row, index):
    """SimpleQA: a short factual question and its one answer, marked by alias match (S1)."""
    need(row, ("problem", "answer"), "simpleqa")
    answer = str(row["answer"]).strip()
    return item(str(row["problem"]).strip(), answer=answer, ident=f"simpleqa:{index}", aliases=[answer])


def adapt_squad_v2(row, index):
    """SQuAD v2: a passage and a question, answers as spans, with unanswerable questions kept (S2)."""
    return _span_items(row, index, "squad-v2")


def adapt_xquad(row, index):
    """XQuAD: the same passage and question shape as SQuAD, in one of twelve languages (S2)."""
    return _span_items(row, index, "xquad")


def adapt_tydiqa(row, index):
    """TyDi QA, gold passage task: a passage and a question, answers as spans (S2)."""
    return _span_items(row, index, "tydiqa")


def adapt_hotpotqa(row, index):
    """HotpotQA distractor setting: the ten paragraphs, each headed by its title, then the question (S2)."""
    need(row, ("context", "question", "answer"), "hotpotqa")
    titles, sentences = row["context"]["title"], row["context"]["sentences"]
    passage = "\n".join(f"{title}: {''.join(sents)}" for title, sents in zip(titles, sentences, strict=False))
    answer = str(row["answer"]).strip()
    return item(_passage_question(passage, str(row["question"]).strip()), answer=answer, ident=str(row["id"]),
                answers=[answer], unanswerable=False)


def adapt_musique(row, index):
    """MuSiQue answerable set: the paragraphs, the question, and the answer with its aliases (S2).

    A row marked unanswerable keeps no answer, so a model that declines to answer is right to.
    """
    need(row, ("paragraphs", "question", "answer", "answer_aliases", "answerable"), "musique")
    passage = "\n".join(f"{p['title']}: {p['paragraph_text']}" for p in row["paragraphs"])
    answers = [str(a).strip() for a in [row["answer"], *row["answer_aliases"]] if str(a).strip()]
    answerable = bool(row["answerable"])
    return item(_passage_question(passage, str(row["question"]).strip()),
                answer=answers[0] if answerable and answers else None, ident=str(row["id"]),
                answers=answers if answerable else [], unanswerable=not answerable)


def adapt_cnn_dailymail(row, index):
    """CNN/DailyMail: the article is the input and its highlights are the reference summary (S3, ROUGE)."""
    need(row, ("article", "highlights", "id"), "cnn-dailymail")
    reference = str(row["highlights"]).strip()
    return item(str(row["article"]).strip(), answer=reference, ident=str(row["id"]), references=[reference])


def adapt_xsum(row, index):
    """XSum: a news article is the input and its one-sentence summary is the reference (S3, ROUGE)."""
    need(row, ("document", "summary", "id"), "xsum")
    reference = str(row["summary"]).strip()
    return item(str(row["document"]).strip(), answer=reference, ident=str(row["id"]), references=[reference])


def adapt_samsum(row, index):
    """SamSum: a messenger style dialogue and its summary, scored by ROUGE (S3)."""
    need(row, ("dialogue", "summary", "id"), "samsum")
    reference = str(row["summary"]).strip()
    return item(str(row["dialogue"]).strip(), answer=reference, ident=str(row["id"]), references=[reference])


def adapt_narrativeqa(row, index):
    """NarrativeQA on its summaries, not the full books: the summary and the question, scored by ROUGE against the
    accepted answers (S3). The first answer is the reference; every answer is kept in `meta`.
    """
    need(row, ("document", "question", "answers"), "narrativeqa")
    summary = str(row["document"]["summary"]["text"]).strip()
    answers = [str(a["text"]).strip() for a in row["answers"] if str(a["text"]).strip()]
    return item(_passage_question(summary, str(row["question"]["text"]).strip()),
                answer=answers[0] if answers else None, ident=str(row["document"]["id"]), answers=answers,
                references=answers)


ADAPTERS = {
    "simpleqa": adapt_simpleqa,
    "squad-v2": adapt_squad_v2,
    "xquad": adapt_xquad,
    "tydiqa": adapt_tydiqa,
    "hotpotqa": adapt_hotpotqa,
    "musique": adapt_musique,
    "cnn-dailymail": adapt_cnn_dailymail,
    "xsum": adapt_xsum,
    "samsum": adapt_samsum,
    "narrativeqa": adapt_narrativeqa,
}

#: Every file of every set, pinned: the host repo, the branch it was read from, the commit, and sha256 and
#: bytes per file. Built by reading each host's public metadata at its public revision; no file was downloaded
#: here except the small non-LFS ones, whose sha256 was computed from their bytes.
PINS = {
    "simpleqa": {
        "repo": "basicv8vc/SimpleQA",
        "ref": "main",
        "revision": "e319282ab125c3dbd0c7fd00be2e4dd54e7e8f94",
        "files": [
        ("simple_qa_test_set.csv", "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032", 2012910),

        ],
    },
    "squad-v2": {
        "repo": "rajpurkar/squad_v2",
        "ref": "main",
        "revision": "3ffb306f725f7d2ce8394bc1873b24868140c412",
        "files": [
        ("squad_v2/validation-00000-of-00001.parquet",
         "0560174ab095c5ac0a8c8dc8da05f1625453c45a77e4ce9cabc6947ddfdd24cb", 1350511),
        ],
    },
    "xquad": {
        "repo": "google/xquad",
        "ref": "main",
        "revision": "51adfef1c1287aab1d2d91b5bead9bcfb9c68583",
        "files": [
        ("xquad.ar/validation-00000-of-00001.parquet",
         "5af9e1a441be52d406aa2cf095aadd319fb4173463f363ee79ff3049ce037d0f", 263002),
        ("xquad.de/validation-00000-of-00001.parquet",
         "b52b5c144d88c0dc44096c26ecbc5a9b799416456a86e5aaa272171fb529c145", 241957),
        ("xquad.el/validation-00000-of-00001.parquet",
         "26722d97e8e1d5cfa7b7c96065f2d231d84fc2a695e3feb797447955bac87e14", 324379),
        ("xquad.en/validation-00000-of-00001.parquet",
         "e769714c0b750622a2a70e3b5250f6040ef8578e859dff0b9faf4612287e0083", 212372),
        ("xquad.es/validation-00000-of-00001.parquet",
         "69b6ad587e2ebcb0b00105f6736661154f9b1ce95eaa581bcac240d6edfc11ce", 236874),
        ("xquad.hi/validation-00000-of-00001.parquet",
         "e6c7be8500401994d4812db12380239b4ca844c21b650ebdd393d4aba045177e", 322083),
        ("xquad.ro/validation-00000-of-00001.parquet",
         "3ed040cad2980e5d107dfa392a7b20be0352c85af52e1b1919fa3045ee665b95", 244467),
        ("xquad.ru/validation-00000-of-00001.parquet",
         "90034e23fcdf29dbfc589951a160240cbf8e82afcb10995cfaf7e4ea98d10232", 321728),
        ("xquad.th/validation-00000-of-00001.parquet",
         "8fe604323dc84933b42c64f932ab5b3639de375750a20cb7c0937aced0f4bfe0", 337307),
        ("xquad.tr/validation-00000-of-00001.parquet",
         "6f788cc02246404a76bb890c3fc7beede9b6d4933f0fd23e841de95f7db3f5e9", 228364),
        ("xquad.vi/validation-00000-of-00001.parquet",
         "52442ff8696ea0efa6595c67f2cdbd1a366e12cdb0dcaabbe0855bc4b5724ced", 237644),
        ("xquad.zh/validation-00000-of-00001.parquet",
         "6d9033e82b2a1dbf67b66025e84fab9a44e13dc91401e4914a9529db784146f6", 205768),
        ],
    },
    "tydiqa": {
        "repo": "google-research-datasets/tydiqa",
        "ref": "main",
        "revision": "da78f23f9119363459acbaf46bf89426ff26c259",
        "files": [
        ("secondary_task/validation-00000-of-00001.parquet",
         "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d", 2484180),
        ],
    },
    "hotpotqa": {
        "repo": "hotpotqa/hotpot_qa",
        "ref": "main",
        "revision": "1908d6afbbead072334abe2965f91bd2709910ab",
        "files": [
        ("distractor/validation-00000-of-00001.parquet",
         "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6", 27452575),
        ],
    },
    "musique": {
        "repo": "dgslibisey/MuSiQue",
        "ref": "main",
        "revision": "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321",
        "files": [
        ("musique_ans_v1.0_dev.jsonl", "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b", 30439728),
        ],
    },
    "cnn-dailymail": {
        "repo": "abisee/cnn_dailymail",
        "ref": "main",
        "revision": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
        "files": [
        ("3.0.0/test-00000-of-00001.parquet",
         "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e", 30000471),
        ],
    },
    "xsum": {
        "repo": "EdinburghNLP/xsum",
        "ref": "main",
        "revision": "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9",
        "files": [
        ("data/test-00000-of-00001.parquet",
         "224e9dbc6fed987759c1954603b43cb280b8d475d78893779130aa707d967ed7", 16731226),
        ],
    },
    "samsum": {
        "repo": "knkarthick/samsum",
        "ref": "main",
        "revision": "6b929ff10edec703164e3ddb2e94aae058c9ab5f",
        "files": [
        ("test.csv", "0c1da58c77766d5eefaf89ee6c48133481df0730d706bcf826d01efd274d5e13", 521859),

        ],
    },
    "narrativeqa": {
        "repo": "deepmind/narrativeqa",
        "ref": "main",
        "revision": "2e643e7363944af1c33a652d1c87320d0871c4e4",
        "files": [
        ("data/test-00000-of-00008.parquet",
         "638fe830caab599fd40333b5c6783a83e12e431de35c9dde730d329596456f66", 8559262),
        ("data/test-00001-of-00008.parquet",
         "51acc457d81b38e4cfb048436a239fe415aafa9c559577456720774c0cc5b407", 44507679),
        ("data/test-00002-of-00008.parquet",
         "83f7672070ca24edb5a2844271cfbb18f351fc1fd84be945411a6814a13eb2e3", 101411128),
        ("data/test-00003-of-00008.parquet",
         "2b305c1ac27799d710172855265ba665b8fc258430a97a7994d976414db03021", 221739348),
        ("data/test-00004-of-00008.parquet",
         "c69949be3fe1d57f1171f929f18646eb99410784162b15632e778085a15abb79", 60842742),
        ("data/test-00005-of-00008.parquet",
         "38b87f8c0a4f0dc139808693bd019e2d0eb3a193f0b52fd52977b20b61f793c4", 121182898),
        ("data/test-00006-of-00008.parquet",
         "d0c894370b0cd1462582e89d39924a4e66db5caf69fa8d9ecc75e80284e7091a", 243201775),
        ("data/test-00007-of-00008.parquet",
         "c9eddfda2441b23a7828886c3dad94986e693b989bf663a324c69c87870f2c3b", 58520238),
        ],
    },
    "blend": {
        "repo": "uilab/BLEnD",
        "ref": "main",
        "revision": "8fe567c470780a8ffb1254601fb0988d9d898513",
        "files": [

        ],
    },
    "mkqa": {
        "repo": "apple/mkqa",
        "ref": "refs/convert/parquet",
        "revision": "d7a2b9681ece319c53f8c2fe850eb4b487cec912",
        "files": [
        ("mkqa/train/0000.parquet", "49a9d34fc57b2b93516c7c500c22d9cdfd8b181360e7692ceee8ae5793161946", 27325443),
        ],
    },
    "mlqa": {
        "repo": "facebook/mlqa",
        "ref": "refs/convert/parquet",
        "revision": "0d43d0f635e3d5768fcc252c97bf59cff847859e",
        "files": [
        ("mlqa.ar.ar/test/0000.parquet", "7369aef7f1d85610193ca104bfd4c5c7ec530bcfad333c572eb4bf9225709cc1", 3640597),
        ("mlqa.ar.de/test/0000.parquet", "551596bd2204ea5c48558bcc8f88e6acb4d206587b8050ab9453256cede425c8", 1021541),
        ("mlqa.ar.en/test/0000.parquet", "4462f8e265ed9d45a5fd0533f856307fd8daa3b1dde279ec58b72aafc0a6e74c", 3594208),
        ("mlqa.ar.es/test/0000.parquet", "6ca93cbbb3c98453e36e89065460ef95a82419a99f3a367e3179c5484b6b93d3", 1394595),
        ("mlqa.ar.hi/test/0000.parquet", "7fbb8ef7e64aaa764058de0aa14be68ad53ac3f29624fa93f9e4ac37a78d5404", 1228257),
        ("mlqa.ar.vi/test/0000.parquet", "af455f879b9f43621275d403042c41af19566581c5b9f2a361c79edbd97027a0", 1506081),
        ("mlqa.ar.zh/test/0000.parquet", "de0868f5a0bf2c9b5e0e41ffaaf3b7c25d744314310d19c63d0293a00ba18764", 1429115),
        ("mlqa.de.ar/test/0000.parquet", "9650fa762f721502299291eee67eb4312ea94c2318fa371cc6234492c0beb287", 909853),
        ("mlqa.de.de/test/0000.parquet", "bd04f76d178a39f8f3bb8560b8f05f7775ca00aa812a4931a94d3b511dc35bd0", 2462184),
        ("mlqa.de.en/test/0000.parquet", "cfa28da2c03bdf71b914993d54b88f715ec48595b9f3641bca45548bc6890350", 2443789),
        ("mlqa.de.es/test/0000.parquet", "894f2d01e6c97c34e544c6febd4f6f52ab7e20dcfd47be38c309cb1c08a0aabe", 983860),
        ("mlqa.de.hi/test/0000.parquet", "3908a2d926cfef64f1b5a59c61e5a42a0bd466026517597daaf7d6d7480a2530", 765935),
        ("mlqa.de.vi/test/0000.parquet", "4db9cc5a2164688413a1594f388bd9f063a9d677b17ec99c4ac51f67730722d0", 953965),
        ("mlqa.de.zh/test/0000.parquet", "54b2b6dc3988efad3ecc6d5f63fcb92e0ace7dc7696a43f87e4b49972cd95414", 914049),
        ("mlqa.en.ar/test/0000.parquet", "6e06635e0ad2ffc4802b08e6da47c9b8dd46c1782b5f49beba73894d5544c4ac", 3549260),
        ("mlqa.en.de/test/0000.parquet", "47d4496362b32282b0658bdd710e9adc178d50b562c776cb924d10bafaa2e768", 2838859),
        ("mlqa.en.en/test/0000.parquet", "78e612ddce0503ebd583b02a807d0d218992daf7f53c027a2edf11bf4564f1cf", 7394618),
        ("mlqa.en.es/test/0000.parquet", "89ab73e0b92b614589a2ac9c8cbc33a314c4a5a168a5b24d6b24047973e72b37", 3407240),
        ("mlqa.en.hi/test/0000.parquet", "e0e49e2b9dea15c89e8129311529d33ca4f463d4b91e6789a36a6e452063a408", 3155471),
        ("mlqa.en.vi/test/0000.parquet", "4494e47dea3847f2b0d6e527146108fabef8672db4cf8118d09683231973c133", 3768988),
        ("mlqa.en.zh/test/0000.parquet", "286b59245e2232ae7e217c9bdeb177fad2dae184ff42d6e1c55b7ca47be9b445", 3545128),
        ("mlqa.es.ar/test/0000.parquet", "5640f8bd3ed8986c7c28037b6b115e6bbc2fe5a0de9fd99ad89d87277f3b7f29", 996283),
        ("mlqa.es.de/test/0000.parquet", "741e73b7f7990cfa491034a6b50e767329cc53d7a5e2c716bc13bebd63e01cd6", 831184),
        ("mlqa.es.en/test/0000.parquet", "1cfb32b295f393cb782dc0cc0240919bf9c5abc936a9fc7ee3612e2a2738da69", 2533051),
        ("mlqa.es.es/test/0000.parquet", "50ac23b5ddf27ad056fc90d143984c7d89b78e49341866354140438a7f82ae30", 2545856),
        ("mlqa.es.hi/test/0000.parquet", "b63132cab3b3133023e4f237404e32b168a90d2a3c20e03d8919357bd3350ca1", 828518),
        ("mlqa.es.vi/test/0000.parquet", "a374987abb90f794e08f559dc8dc884b897e75d83ef930b503831831534465d0", 1053277),
        ("mlqa.es.zh/test/0000.parquet", "873faf187ac52a52b766c52048875108e9b463c2070e5e79b87153899131ae05", 991206),
        ("mlqa.hi.ar/test/0000.parquet", "4afef9fc74e8a7529b172416f510d75cbc37d2a55400edb884824869806ae86b", 1388901),
        ("mlqa.hi.de/test/0000.parquet", "9477e6648a3e9dfc61bb24fef4d650b39c4dadde6ea53b396f501bca9ca7e2eb", 1119995),
        ("mlqa.hi.en/test/0000.parquet", "b998023ad30b33ab5cc2838cdcff46bad9b6dcbe6f47684db9f42705afada77b", 3712147),
        ("mlqa.hi.es/test/0000.parquet", "d1f02a83cb8e820fdb7701bb4dd4c2b08f5f7c8d6aea7b6a1bd6aa60b451d726", 1325194),
        ("mlqa.hi.hi/test/0000.parquet", "aa529de8907aa4c3cf079bf15ad304b57a2516f1b5b62254a7eb9eb99dc8404d", 3807388),
        ("mlqa.hi.vi/test/0000.parquet", "1a34f261b065a76431135ae39ef31a9ff9f4c1469d3a0aeba300dd68d1e333c8", 1531488),
        ("mlqa.hi.zh/test/0000.parquet", "5eb18372a3a9f8b48393333495f8c2a297b4fe7033f8f3f1491d25f325b7d670", 1458558),
        ("mlqa.vi.ar/test/0000.parquet", "bc298e60ed8a116fdf4746a36400974a00aee83366fcb18cb78952d521f28bba", 1511355),
        ("mlqa.vi.de/test/0000.parquet", "ac299df2b7244b5b7326ebfb1bc9f19174fa49117d686f875876b5585a9615a5", 1107479),
        ("mlqa.vi.en/test/0000.parquet", "eb2d0c490ea8fbff7bf6473d64b5318aef3c17ba15b898598814e83c1af44ba5", 3670692),
        ("mlqa.vi.es/test/0000.parquet", "3a12d769d41ed103e3e50a297000623aa3d8b834433e790624866b52f58645ab", 1444211),
        ("mlqa.vi.hi/test/0000.parquet", "437399196ff22ab18b1989ef362c5f9129d429ac06e6b1fe6af7a7a1776a4d4f", 1219066),
        ("mlqa.vi.vi/test/0000.parquet", "e8538e64ace62d038ba73572e17aef852538d1d7e060dce5da2d7488dbf225ec", 3703194),
        ("mlqa.vi.zh/test/0000.parquet", "21e03f0744e8316d48c84bb8e2b3eba2f64069da6d697b75a3501b0afba824d8", 1412072),
        ("mlqa.zh.ar/test/0000.parquet", "2ab69ba4d3933d61d3d58544b9556c0cec314b726da2a586467dfaa43dfbb41c", 1098680),
        ("mlqa.zh.de/test/0000.parquet", "3bdc89a47b4ad3dd9c26c1fdc06d6ac6444fef1985521f5447f92306c2276c7e", 872966),
        ("mlqa.zh.en/test/0000.parquet", "e20d621acf6bbc98e2ba2a08581ee99ddf0bba47e36ce2d1b1494b6a70a44faa", 2780448),
        ("mlqa.zh.es/test/0000.parquet", "a5292f5e0d65cde5da4edf49c54486b96b150663afe3d97d15fb6439ad6ad7b8", 1103957),
        ("mlqa.zh.hi/test/0000.parquet", "810f40c98d5daa647c5fcd1b9086d07bac85122ad6ad838a18c4775b5bef4b2e", 917588),
        ("mlqa.zh.vi/test/0000.parquet", "357316e7af6472ccd622363f0c845be0075d0e9310049190b04f484e8eee01dd", 1129383),
        ("mlqa.zh.zh/test/0000.parquet", "6a7e08ae9d827a584302c9745575cd084ff717cbc45dd1461f32d9365b31f3ae", 2777806),
        ],
    },
    "coqa": {
        "repo": "stanfordnlp/coqa",
        "ref": "main",
        "revision": "0d9e9952f1ef6e5415492d3d84b5873259137e3c",
        "files": [
        ("data/validation-00000-of-00001.parquet",
         "d66f4811dd137818923a3db7a629ce3cf9e73977b5e2541471311c1566bf349f", 793144),
        ],
    },
    "quac": {
        "repo": "allenai/quac",
        "ref": "refs/convert/parquet",
        "revision": "768addbf2099da8efabd67d3a669f6483b813c1b",
        "files": [
        ("plain_text/validation/0000.parquet",
         "9701bfc0cbb60cd9b90e2419effc59f5b8cd5057b987f861ec7b0c25c90c6b7a", 3601460),
        ],
    },
    "qasper": {
        "repo": "allenai/qasper",
        "ref": "refs/convert/parquet",
        "revision": "06806e4608976fc2fac0a090ac425d5b2b29caf4",
        "files": [
        ("qasper/test/0000.parquet", "206d05a86672dc330a47de4ff95eb0042d5ce0c74a84885bc3d15c36ae67b86e", 7074873),
        ("qasper/validation/0000.parquet", "089781b91c337d348dd9e8b57cc8adc100ed2d9cab84a6127402bcccf1559222", 4749127),
        ],
    },
    "multi-news": {
        "repo": "alexfabbri/multi_news",
        "ref": "refs/convert/parquet",
        "revision": "4b42aeea3ec9fb96cdadd37e25e635d36b540713",
        "files": [
        ("default/test/0000.parquet", "a6b78d4dd5849df1aa79c7ad0829651fbe80f5748110d7652c6b95223b9303b7", 40125265),
        ("default/validation/0000.parquet",
         "47c0db5e86238a9d3b3c0b55d33ed6bde66e6b1a88b4b2451243821c36d2f327", 39507199),
        ],
    },
    "qmsum": {
        "repo": "Yale-LILY/QMSum",
        "ref": "github",
        "revision": "83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e",
        "files": [

        ],
    },
    "flores-plus": {
        "repo": "openlanguagedata/flores_plus",
        "ref": "main",
        "revision": "678db6d442be1fba659c835c24dffb50e079ce38",
        "files": [

        ],
    },
}


# The spec key is `id` in every catalogue record, so the parameter keeps that name.
def _spec(id, name, scorer, kind, tells, note="", adapter=None, reason=None):  # noqa: A002
    return build_from_pins(PINS, BATCH, id, id=id, name=name, scorer=scorer, kind=kind, tells=tells, note=note,
                           runnable=adapter is not None and reason is None, adapter=adapter, reason=reason)


SPECS = [
    _spec("simpleqa", "SimpleQA", "S1", "alias",
          "Whether a model knows the answer to a short factual question about a named person, place or thing, marked "
          "by "
          "exact alias match, so it is a lower bound and not the judged score.",
          note="the test set file of the open release; one accepted answer per question", adapter=adapt_simpleqa),
    _spec("squad-v2", "SQuAD v2", "S2", "span",
          "Whether a model can answer a reading question from a Wikipedia passage, and declines when the passage does "
          "not "
          "hold the answer.",
          note="the validation split, 11,873 questions; questions with no answer are kept and marked unanswerable",
          adapter=adapt_squad_v2),
    _spec("xquad", "XQuAD", "S2", "span",
          "Whether a model answers reading questions in twelve languages, the English SQuAD questions translated.",
          note="the validation split of each of the twelve languages, 1,190 questions each", adapter=adapt_xquad),
    _spec("tydiqa", "TyDi QA (gold passage)", "S2", "span",
          "Whether a model answers a question written in one of eleven languages from the passage a person judged "
          "relevant.",
          note="the validation split of the gold passage task; questions with no answer are kept and marked "
          "unanswerable",
          adapter=adapt_tydiqa),
    _spec("hotpotqa", "HotpotQA (distractor)", "S2", "span",
          "Whether a model can answer a question that needs two Wikipedia paragraphs among ten, several of them "
          "distractors.",
          note="the validation split of the distractor setting, 7,405 questions", adapter=adapt_hotpotqa),
    _spec("musique", "MuSiQue", "S2", "span",
          "Whether a model answers a multi hop question built from single hop questions, and declines when the "
          "paragraphs "
          "cannot answer it.",
          note="the development set; every accepted alias counts; unanswerable questions are "
          "kept", adapter=adapt_musique),
    _spec("cnn-dailymail", "CNN/DailyMail", "S3", "summary",
          "How closely a model's summary of a news article matches the published highlights.",
          note="the test split of version 3.0.0, 11,490 articles; ROUGE 1, 2 and L against the highlights",
          adapter=adapt_cnn_dailymail),
    _spec("xsum", "XSum", "S3", "summary",
          "How closely a model's one sentence summary of a news article matches the reference sentence.",
          note="the test split, 11,334 articles", adapter=adapt_xsum),
    _spec("samsum", "SAMSum", "S3", "summary",
          "How closely a model summarises a short messenger style dialogue against a person written summary.",
          note="the test split, 819 dialogues", adapter=adapt_samsum),
    _spec("narrativeqa", "NarrativeQA", "S3", "summary",
          "How closely a model's answer to a question about a story, read from its summary, matches the accepted "
          "answers.",
          note="the test split, on the story summaries and not the full books; the first accepted answer is the "
          "reference",
          adapter=adapt_narrativeqa),
    _spec("blend", "BLEnD", "S1", "alias",
          "Whether a model knows everyday facts that differ between cultures, in the languages of the countries "
          "concerned.",
          reason="the annotation files for each country are pinned, but their columns are not checked against a real "
          "row, "
                 "so no adapter is written yet"),
    _spec("mkqa", "MKQA", "S1", "alias",
          "Whether a model answers open questions in twenty six languages with short answers that are marked by alias "
          "match.",
          reason="the parquet conversion is pinned, but its columns are not checked against a real row, so no adapter "
          "is "
                 "written yet"),
    _spec("mlqa", "MLQA", "S2", "span",
          "Whether a model answers reading questions in seven languages, from passages in the same language or "
          "another.",
          reason="the conversion is pinned for the test splits, but the language pairs to use and the columns are not "
                 "checked yet"),
    _spec("coqa", "CoQA", "S2", "span",
          "Whether a model answers a chain of conversational questions about a story, where each question leans on the "
          "ones "
          "before it.",
          reason="the story and the question chain are nested, and the turn order and the earlier answers are not "
          "checked "
                 "against a real row yet"),
    _spec("quac", "QuAC", "S2", "span",
          "Whether a model answers an information seeking dialogue question from a section of a Wikipedia article.",
          reason="the conversion is pinned, but its columns are not checked against a real row, so no adapter is "
          "written yet"),
    _spec("qasper", "QASPER", "S2", "span",
          "Whether a model answers questions about research papers, from the evidence in the paper's own text.",
          reason="each paper is long and its questions need their evidence paragraphs, a retrieval step that is not "
          "written yet"),
    _spec("multi-news", "Multi-News", "S3", "summary",
          "How closely a model's summary of several news articles on one event matches the reference summary.",
          reason="the conversion is pinned, but its columns are not checked against a real row, so no adapter is "
          "written yet"),
    _spec("qmsum", "QMSum", "S3", "summary",
          "How closely a model's summary of a meeting, answering a query about it, matches the reference summary.",
          reason="there is no Hugging Face copy; the GitHub files are pinned, but their layout is not checked yet"),
    _spec("flores-plus", "FLORES+", "S4", "translation",
          "How closely a model's translation of a sentence matches the reference, measured by chrF.",
          reason="gated on Hugging Face: the terms must be accepted on the host with a signed in account, which this "
          "engine "
                 "does not do"),
]

BY_ID = {spec["id"]: spec for spec in SPECS}
