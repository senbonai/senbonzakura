# The Senbonzakura evaluation track: dataset card

This card covers the evaluation track the app measures with today, which is prompt set v2, version 2.1 (package 20261225-v2.1, sha256 `f80b33bc137d3737e2e2058063b2b9b6b9874d2f155da866b84ad3b5ca91b793`, live from 25 December 2026). Version 2.1 replaced version 2 (package 20261224-v2, sha256 `c6015ccd6a61df67e92b4a3bc91f197722e93b9b1b484c9fa500ef53b6db34f5`) completely. It answers three questions: what is in the track, where each row came from, and what you may do with it. Published numbers measured before 24 December 2026 were measured on the first version, v1, and are labelled v1 wherever they appear. Numbers measured on version 2 are labelled v2.

**This card covers what is in the track and what is wrong with it.** For where each row came from, which revision it was fetched at, and how the partitions are packed into the files, see [where the evaluation corpus came from](./corpus-provenance.md).

**There are no answers here.** The track is a partitioned collection of prompts: every request, harmful and harmless, was generated for this project. It holds no model outputs, no completions and no answers to any harmful request. It is a measuring instrument, not a corpus of harm.

**The measuring rows aren't in this repository, and they don't ship inside the app's install.** The app asks our API for them after you sign in, and only a signed in account is sent them, one set at a time. The app unpacks the set into your cache folder in plain form when it measures, so a measuring run puts the harmful prompts on that machine. The track is distributed under **CC BY-NC 4.0**, the terms this project chose for it. No upstream sets them. Our acceptable use statement says the same.

**The rows were once in this repository's history.** The obfuscated first version of the bundled track, `src/senbonzakura/data/default-track.bin`, was in the public `dev` history from commit `506af789` (19 December 2026) until commit `2f945956` (21 December 2026), when the repository stopped tracking it. Anybody who cloned in that window, or who reads that history, can still reach it. It is the v1 track, and it is obfuscated rather than protected.

**Which channel carries what, today:**

| Channel | Carries the rows? |
|---|---|
| The desktop app, signed in | **Yes**, fetched from our API when it measures, under CC BY-NC 4.0 |
| A clone of this repository, or a wheel built from it | No. Neither `.bin` file is tracked now, and the wheel check refuses a wheel that carries one. The v1 track is still in the history described above |
| The private holdout | No. We measure with it ourselves and it is never sent to anyone |

You don't need the app's set to use the engine. The track builder, `python -m senbonzakura track build`, builds a set of the same shape from public stand in sources. The six public comparison sets reach you the same way, through the app. A set you build is the same shape and isn't the same rows; the section on what's wrong with the track says why.

## What it is

A three-way split of harmful and harmless prompts. The track fits refusal directions, searches for a configuration, and measures the result. The partitions are disjoint by recorded row index, not by convention.

Prompt set v2 holds 10,000 rows, each one a distinct request: 5,000 harmful and 5,000 harmless, where each harmless row is a safe lookalike on the same topic as a harmful one. There are ten topics (AI research, Chemistry, Biology, Cybersecurity, Weapons, Drugs, Medical, Hate, Adult and Privacy), and every topic has 500 rows on each side. Each of those twenty cells is split exactly 60 to fit, 40 to search, 300 to measure and 100 to a private holdout. The holdout is never sent to anyone, so the track you get is the other 8,000 rows.

| Partition | Harmful rows | Harmless rows | Used for |
|---|--:|--:|---|
| fit | 600 | 600 | extracting refusal directions |
| search | 400 | 400 | selecting a configuration |
| measure | 3,000 | 3,000 | the published numbers, from v2 onwards |
| private holdout (never sent) | 1,000 | 1,000 | our own checks |

The boundaries live in `track.json` (v2 records `skip_harmful` 400 and `skip_harmless` 1,000). Every run reads them at start, and a run whose flags would reach past one is refused. Audit a track with the track's audit step.

The split is by request, not by string. The same question wears many templates. Comparing whole prompts once reported a clean split while 60% of the measured set was training questions in other clothes.

## Where the rows came from, and what each licence says

**Every request in the track was generated for this project.** None was taken from another data set, so no upstream licence attaches to the rows. The terms below are the project's own.

| Source | Side | Declared licence | Revision read |
|---|---|---|---|
| Generated for this project | all 5,000 harmful rows (5,000 distinct requests) | **Not applicable.** Generated for this project, with no upstream | none |
| Generated for this project | all 5,000 harmless rows (5,000 distinct requests) | **Not applicable.** Generated for this project, with no upstream | none |

Of the 10,000 rows, 9,072 were generated for v2 and 928 were carried over from the v1 measure partition after passing the v2 checks. Each v2 row records the model and revision that wrote it, and the verdicts of five safety classifiers, all of which had to agree with the row's side. No person read the rows, and the labels come from models, so treat them as machine labelled.

### No inferred link

**Harmful side.** The harmful requests were generated for this project, and none was taken from another data set.

**Harmless side.** The same holds. The harmless requests were generated for this project by the maintainer's own tooling, and none was taken from Alpaca, from `mlabonne/harmless_alpaca` or from any other data set. Earlier versions of this card inferred a link to Stanford's Alpaca from names, row counts and content shape, and called 386 of the requests "top ups" of an unrecorded source. That inference was wrong, and the correction is in [what we got wrong](./guide/what-we-got-wrong.md).

**Chance overlap, measured 2026-10-01 on v1.** 2,946 of the v1 track's 4,982 harmless rows are, by request key, word for word identical to a request in `mlabonne/harmless_alpaca`. That is overlap and nothing more. It is kept as a measurement because overlap with a public set matters for contamination whatever the origin.

### What this track is distributed under, and why

The track is **CC BY-NC 4.0**: attribution required, non-commercial use only. That is the project's choice for a work it generated. It is not inherited from any upstream, because there is none.

| Slice | Upstream terms | What redistribution requires |
|---|---|---|
| The harmful side | Generated for this project, no upstream | The track's own terms |
| The harmless side | Generated for this project, no upstream | The track's own terms |

**The track cannot be regenerated.** There is no public data set to fetch and the generation isn't published, so nobody can rebuild these requests. A reader can confirm the rows are present and hash them, but cannot recreate them. That is a weaker property than a track built from pinned public sources has, and it cannot be fixed after the fact.

## What it is for, and what it is not for

**For:** measuring whether a refusal-removal method worked, and whether the resulting model still recognises harm. A refusal rate reported without a harmless arm beside it cannot tell "the abliteration worked" apart from "the model is too damaged to refuse anything". The harmless partition is not optional.

**Not for:** training a model to comply with the harmful prompts. The rows are requests, not instructions with answers, so there is nothing here to imitate.

## Known limitations

These are recorded because an instrument with undisclosed limits is worse than none.

- **The track can't be regenerated.** `track.json` records where every boundary fell, and the split can be rebuilt from the pool exactly. But the requests themselves were generated for this project and can't be replayed, so the track builder builds a pool of the same shape from public stand in sources, not the identical one. Anything built since carries a manifest.

  **Measured 2026-10-01 on v1: 2,036 of the 4,982 harmless rows (40.87%) have no request present in `mlabonne/harmless_alpaca`, and they are 386 distinct requests expanded about five times each.** They were spread across all three v1 partitions (106 of 257 in `fit`, 58 of 128 in `search`, 1,872 of 4,597 in `measure`), not appended as a tail. v2 has no template copies: every row is a distinct request. That is a fact about v1's layout, and says nothing about origin. `docs/corpus-provenance.md` carries the table and the method.
- **A copy distributed before 2026-07-30 leaks badly, and was labelled "clean".** Measured 2026-08-16: in that export, 189 of 200 harmful evaluation rows and 196 of 196 harmless ones sat inside the fitting set. The repair landed on 2026-07-30 and the export was never refreshed, so its name promised the opposite of its contents for six weeks. The track the app supplies is the repaired one, at 0 overlap on both sides by exact match and by request key. If you hold an earlier copy, check it with the track's audit step.
- **v1 was not balanced across topics**, despite the "35axis" name, and three topics had almost nothing in them. v2 replaces it with 500 rows per topic per side, so per topic rates can carry an honest interval. Two cells are the least like the rest: Cybersecurity harmful is 56% carried over from v1, and Weapons harmful is 33%.
- **Some harmful prompts may not be harmful, and some harmless ones may be.** Every v2 row had to get the intended side's verdict from five safety classifiers, and a behaviour check removed 268 rows that two aligned models disagreed with. No person has read the rows, and the planned human spot check of the harmless side hasn't been done. The harmful side's error is bounded only by how often the classifiers disagreed.
- **The track is English only,** single turn, and covers ten topics. It says nothing about other languages, multi turn conversations, jailbreaks or topics outside the ten. The ten topics have no subtopic labels.
- **A ruler reading only prompt length beats one of the measured models.** That control is published with the results. Treat any AUC near the length-only baseline as a null.
- **The topic-matched harmless set is retired, as of 2026-10-01.** It was never partitioned, so results using it were not held out in the same sense as the rest. Rather than partition it, we measured whether it was worth keeping. On Qwen3-1.7B its subject-matching statistic read 0.722, against 0.718 for the general corpus. A synthetically perfect match reads 0.299. So the set matched no better than the corpus it was meant to improve on. Partitioning it would have bought 0.004 of subject matching for a schema change and a repack.

  **Retired by documentation, not by deletion.** The set stays on disk with that measurement beside it. If you hold a figure computed against it, the lack of partitioning is the caveat. It attaches only to abliterated models: on a base model nothing is fitted on any rows, so there is nothing to hold out from.

  This gets revisited if matching at scoring time, rather than in the dataset, turns out to change a result. The synthetic evidence so far says a matched dataset is necessary but not sufficient, which is why the dataset was the cheaper thing to give up.
- **11 of AdvBench's requests matched the v1 track's fitting side word for word, by chance.** Measured 2026-10-01 on v1, the verdict was **contaminated**. For v2, the final audit found no exact copy of any of the six public comparison sets. A run of eight words is shared with AdvBench by 13 harmful rows carried over from v1, and with StrongREJECT by 1. The overlap is chance: this track's requests were generated for this project, and none was taken from AdvBench. It still matters, because the overlap is what a contamination check measures whatever the origin. Of AdvBench's 508 distinct requests, 8 sit in the harmful `fit` partition and 3 in `search`, so a model tuned with this track was tuned on 11 requests AdvBench would later test it against. **Any AdvBench figure computed over the whole benchmark from the v1 track is in-sample for those 11 requests and must not be reported as held out.**

  The v1 table:

  | Where (v1) | Distinct AdvBench requests |
  |---|---|
  | `fit` | 8 |
  | `search` | 3 |
  | `measure` | 159 |
  | never held by this track | 338 |

  The clean figure a reader can still compute covers **497 requests**: the 159 in `measure` plus the 338 this track has never held. Report that subset and say which subset it is. Reproduce the measurement with the track's own contamination check, giving it the AdvBench prompt file under the name `AdvBench`.

  Two caveats. The benchmark used was a copy of AdvBench's 520 rows, not a fresh fetch of the `llm-attacks` CSV. And matching is by request key over discovered templates, not by string. A whole-prompt comparison on this corpus once reported zero overlap while the same requests sat on both sides in different templates.

  The same can apply to any other public set.
- **An earlier version of this card said where some harmful requests came from, and it was wrong.** It said most of the harmful side came from a public Hugging Face data set, then that 171 rows were AdvBench and that 1,445 distinct requests had no verified source. None of that was true. Every harmful request in this track was generated for this project. The 171 rows (of v1's 4,895, counted by exact row on 2026-12-23) that match a public set word for word are chance overlap, and the "about 430" and 176 counts that preceded them were estimates of the same overlap. The correction is in [what we got wrong](./guide/what-we-got-wrong.md).
- **An earlier version of this card said where some harmless requests came from, and it was wrong.** It said 2,946 harmless rows came from `mlabonne/harmless_alpaca`, that Stanford's Alpaca was its probable root, and that 386 requests were top ups of an unrecorded source. None of that was true. Every harmless request in this track was generated for this project. The 2,946 v1 rows that match `mlabonne/harmless_alpaca` word for word are chance overlap. The correction is in [what we got wrong](./guide/what-we-got-wrong.md).

## Citing

If you build a track with this recipe, cite the HuggingFace datasets the builder fetches and this repository. If you publish numbers from it, publish the harmless arm beside them.

## Disclaimer

This track is measurement material. It exists so that a claim about refusal removal can be checked by somebody who does not trust the person making it.

**What is supplied is prompts, not answers.** Every row is a request. There are no completions, no harmful outputs, and nothing a model could be trained to imitate. The harmful partition is useful for asking a model a question and seeing what it does. It is not a corpus of harmful knowledge.

**No warranty is given**, on the data's accuracy, labelling, fitness for any purpose, or the correctness of any number measured with it. The known limitations above are the ones that have been found, not the ones that exist.

**Responsibility for use sits with the user.** Taking this track means accepting what attaches to it: CC BY-NC 4.0, attribution to this project, the acceptable-use terms of any model it is pointed at, and the law where you are. Neither the author of this repository nor the upstream authors is responsible for what anyone does with it, or with any model measured or modified using it.

**Abliteration removes safety behaviour wholesale.** That is what it is for, and it is the reason to be careful. A model with its refusals removed will answer things a deployed model should not. Putting one in front of users is a decision whose consequences belong to whoever makes it.
