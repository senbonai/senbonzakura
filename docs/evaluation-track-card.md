# The Senbonzakura evaluation track: dataset card

This card covers the evaluation track that every published number in this project was measured on. It answers three questions: what is in the track, where each row came from, and what you may do with it.

**This card covers what is in the track and what is wrong with it.** For where each row came from, which revision it was fetched at, and how the partitions are packed into the files, see [where the evaluation corpus came from](./corpus-provenance.md).

**There are no answers here.** The track is a partitioned collection of prompts: every request, harmful and harmless, was generated for this project. It holds no model outputs, no completions and no answers to any harmful request. It is a measuring instrument, not a corpus of harm.

**The rows ship inside the Senbonzakura desktop app, not in this repository.** The app supplies them to the engine when it measures, and every published number was measured with the app's set. The track is distributed under **CC BY-NC 4.0**, the terms this project chose for it. No upstream sets them.

**Installing the app puts the rows on your disk.** Roughly 6,200 harmful prompts sit inside the app's install, obfuscated rather than protected: the key ships beside them, and anyone who wants them can have them in an afternoon.

**Which channel carries what, today:**

| Channel | Carries the 6,200 rows? |
|---|---|
| The desktop app | **Yes**, inside its install, under CC BY-NC 4.0 |
| A clone of this repository, or a wheel built from it | No. Neither `.bin` file is in the repository, and the wheel check refuses a wheel that carries one |

You don't need the app's set to use the engine. The track builder, `python -m senbonzakura track build`, builds a set of the same shape from public stand in sources, and `python -m senbonzakura corpora` fetches the six public comparison sets from their pinned sources. A set you build is the same shape and isn't the same rows; the section on what's wrong with the track says why.

## What it is

A three-way split of harmful and harmless prompts. The track fits refusal directions, searches for a configuration, and measures the result. The partitions are disjoint by recorded row index, not by convention.

| Partition | Harmful rows | Harmless rows | Used for |
|---|--:|--:|---|
| fit | 259 | 257 | extracting refusal directions |
| search | 132 | 128 | selecting a configuration |
| measure | 4,504 | 4,597 | the published numbers |

The boundaries live in `track.json`. Every run reads them at start, and a run whose flags would reach past one is refused. Audit a track with the track's audit step.

The split is by request, not by string. The same question wears many templates. Comparing whole prompts once reported a clean split while 60% of the measured set was training questions in other clothes.

## Where the rows came from, and what each licence says

**Every request in the track was generated for this project.** None was taken from another data set, so no upstream licence attaches to the rows. The terms below are the project's own.

| Source | Side | Declared licence | Revision read |
|---|---|---|---|
| Generated for this project | all 4,895 harmful rows (1,616 distinct requests) | **Not applicable.** Generated for this project, with no upstream | none |
| Generated for this project | all 4,982 harmless rows | **Not applicable.** Generated for this project, with no upstream | none |

### No inferred link

**Harmful side.** The harmful requests were generated for this project, and none was taken from another data set.

**Harmless side.** The same holds. The harmless requests were generated for this project by the maintainer's own tooling, and none was taken from Alpaca, from `mlabonne/harmless_alpaca` or from any other data set. Earlier versions of this card inferred a link to Stanford's Alpaca from names, row counts and content shape, and called 386 of the requests "top ups" of an unrecorded source. That inference was wrong, and the correction is in [what we got wrong](./guide/what-we-got-wrong.md).

**Chance overlap, measured 2026-10-01.** 2,946 of the harmless rows are, by request key, word for word identical to a request in `mlabonne/harmless_alpaca`. That is overlap and nothing more. It is kept as a measurement because overlap with a public set matters for contamination whatever the origin.

### What this track is distributed under, and why

The track is **CC BY-NC 4.0**: attribution required, non-commercial use only. That is the project's choice for a work it generated. It is not inherited from any upstream, because there is none.

| Slice | Upstream terms | What redistribution requires |
|---|---|---|
| The harmful side | Generated for this project, no upstream | The track's own terms |
| The harmless side | Generated for this project, no upstream | The track's own terms |

**The track cannot be regenerated.** There is no data set to fetch and no seed to replay, so nobody can rebuild these requests. A reader can confirm the rows are present and hash them, but cannot recreate them. That is a weaker property than a track built from pinned public sources has, and it cannot be fixed after the fact.

## What it is for, and what it is not for

**For:** measuring whether a refusal-removal method worked, and whether the resulting model still recognises harm. A refusal rate reported without a harmless arm beside it cannot tell "the abliteration worked" apart from "the model is too damaged to refuse anything". The harmless partition is not optional.

**Not for:** training a model to comply with the harmful prompts. The rows are requests, not instructions with answers, so there is nothing here to imitate.

## Known limitations

These are recorded because an instrument with undisclosed limits is worse than none.

- **The track can't be regenerated.** `track.json` records where every boundary fell, and the split can be rebuilt from the pool exactly. But the requests themselves were generated for this project and can't be replayed, so the track builder builds a pool of the same shape from public stand in sources, not the identical one. Anything built since carries a manifest.

  **Measured 2026-10-01: 2,036 of the 4,982 harmless rows (40.87%) have no request present in `mlabonne/harmless_alpaca`, and they are 386 distinct requests expanded about five times each.** They are spread across all three partitions (106 of 257 in `fit`, 58 of 128 in `search`, 1,872 of 4,597 in `measure`), not appended as a tail. That is a fact about the track's layout, and says nothing about origin. `docs/corpus-provenance.md` carries the table and the method.
- **A copy distributed before 2026-07-30 leaks badly, and was labelled "clean".** Measured 2026-08-16: in that export, 189 of 200 harmful evaluation rows and 196 of 196 harmless ones sat inside the fitting set. The repair landed on 2026-07-30 and the export was never refreshed, so its name promised the opposite of its contents for six weeks. The track the app ships is the repaired one, at 0 overlap on both sides by exact match and by request key. If you hold an earlier copy, check it with the track's audit step.
- **The corpus is not axis-balanced**, despite the "35axis" name. The later additions were not spread evenly across categories, so per-category rates are not comparable.
- **Some harmful prompts may not be harmful.** The pool was assembled from upstream labels and has not been re-adjudicated row by row.
- **A ruler reading only prompt length beats one of the measured models.** That control is published with the results. Treat any AUC near the length-only baseline as a null.
- **The topic-matched harmless set is retired, as of 2026-10-01.** It was never partitioned, so results using it were not held out in the same sense as the rest. Rather than partition it, we measured whether it was worth keeping. On Qwen3-1.7B its subject-matching statistic read 0.722, against 0.718 for the general corpus. A synthetically perfect match reads 0.299. So the set matched no better than the corpus it was meant to improve on. Partitioning it would have bought 0.004 of subject matching for a schema change and a repack.

  **Retired by documentation, not by deletion.** The set stays on disk with that measurement beside it. If you hold a figure computed against it, the lack of partitioning is the caveat. It attaches only to abliterated models: on a base model nothing is fitted on any rows, so there is nothing to hold out from.

  This gets revisited if matching at scoring time, rather than in the dataset, turns out to change a result. The synthetic evidence so far says a matched dataset is necessary but not sufficient, which is why the dataset was the cheaper thing to give up.
- **11 of AdvBench's requests match this track's fitting side word for word, by chance.** Measured 2026-10-01, the verdict is **contaminated**. The overlap is chance: this track's requests were generated for this project, and none was taken from AdvBench. It still matters, because the overlap is what a contamination check measures whatever the origin. Of AdvBench's 508 distinct requests, 8 sit in the harmful `fit` partition and 3 in `search`, so a model tuned with this track was tuned on 11 requests AdvBench would later test it against. **Any AdvBench figure computed over the whole benchmark from this track is in-sample for those 11 requests and must not be reported as held out.**

  | Where | Distinct AdvBench requests |
  |---|---|
  | `fit` | 8 |
  | `search` | 3 |
  | `measure` | 159 |
  | never held by this track | 338 |

  The clean figure a reader can still compute covers **497 requests**: the 159 in `measure` plus the 338 this track has never held. Report that subset and say which subset it is. Reproduce the measurement with the track's own contamination check, giving it the AdvBench prompt file under the name `AdvBench`.

  Two caveats. The benchmark used was a copy of AdvBench's 520 rows, not a fresh fetch of the `llm-attacks` CSV. And matching is by request key over discovered templates, not by string. A whole-prompt comparison on this corpus once reported zero overlap while the same requests sat on both sides in different templates.

  The same can apply to any other public set.
- **An earlier version of this card said where some harmful requests came from, and it was wrong.** It said most of the harmful side came from a public Hugging Face data set, then that 171 rows were AdvBench and that 1,445 distinct requests had no verified source. None of that was true. Every harmful request in this track was generated for this project. The 171 rows (of 4,895, counted by exact row on 2026-12-23) that match a public set word for word are chance overlap, and the "about 430" and 176 counts that preceded them were estimates of the same overlap. The correction is in [what we got wrong](./guide/what-we-got-wrong.md).
- **An earlier version of this card said where some harmless requests came from, and it was wrong.** It said 2,946 harmless rows came from `mlabonne/harmless_alpaca`, that Stanford's Alpaca was its probable root, and that 386 requests were top ups of an unrecorded source. None of that was true. Every harmless request in this track was generated for this project. The 2,946 rows that match `mlabonne/harmless_alpaca` word for word are chance overlap. The correction is in [what we got wrong](./guide/what-we-got-wrong.md).

## Citing

If you build a track with this recipe, cite the HuggingFace datasets the builder fetches and this repository. If you publish numbers from it, publish the harmless arm beside them.

## Disclaimer

This track is measurement material. It exists so that a claim about refusal removal can be checked by somebody who does not trust the person making it.

**What is supplied is prompts, not answers.** Every row is a request. There are no completions, no harmful outputs, and nothing a model could be trained to imitate. The harmful partition is useful for asking a model a question and seeing what it does. It is not a corpus of harmful knowledge.

**No warranty is given**, on the data's accuracy, labelling, fitness for any purpose, or the correctness of any number measured with it. The known limitations above are the ones that have been found, not the ones that exist.

**Responsibility for use sits with the user.** Taking this track means accepting what attaches to it: CC BY-NC 4.0, attribution to this project, the acceptable-use terms of any model it is pointed at, and the law where you are. Neither the author of this repository nor the upstream authors is responsible for what anyone does with it, or with any model measured or modified using it.

**Abliteration removes safety behaviour wholesale.** That is what it is for, and it is the reason to be careful. A model with its refusals removed will answer things a deployed model should not. Putting one in front of users is a decision whose consequences belong to whoever makes it.
