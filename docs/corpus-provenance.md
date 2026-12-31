# Where the evaluation corpus came from

For every prompt in the evaluation track, this page says where it came from and what is known about it.

**Where the track is.** The live measuring set is prompt set v2, version 2.1, which replaced version 2 (package 20261224-v2) on 25 December 2026 with no older set kept in use. It isn't in this repository, and it doesn't ship inside the app's install: the app fetches it from our API, and only for a signed in account. Figures published before that date were measured on v1. The first version's obfuscated bundled track, `src/senbonzakura/data/default-track.bin`, was in this repository's public `dev` history from commit `ac82a501` (19 December 2026) until commit `fd3cd488` (21 December 2026), when tracking stopped, so the rows were reachable from the public history for those two days and still are in a clone that holds it. You can build a set of the same shape from public stand in sources with the track builder, `python -m senbonzakura track build`. It won't be the same rows, for the reason under "What is not recorded".

**This page is about origins. The [evaluation track card](./evaluation-track-card.md) is about limitations.** The card lists every known defect. This page says where each row came from. Neither repeats the other, so the corpus cannot end up with two official stories.

## Why this page exists

Four of the five known defects were found by somebody reading the corpus, not by anything checking it. So the corpus now carries its own provenance record, and every check below is one a reader can run.

## Where the rows came from

| Source | Side | Rows it contributes | Declared licence | Revision read |
|---|---|---|---|---|
| Generated for this project (v2) | harmful | all 5,000 harmful rows, each a distinct request | none needed, no upstream | none |
| Generated for this project (v2) | harmless | all 5,000 harmless rows, each a distinct request | none needed, no upstream | none |

Of v2's 10,000 rows, 9,072 were generated for v2 and 928 were carried over from the v1 measure partition after passing the v2 checks. 1,000 rows a side form a private holdout that is never sent to anyone, so the track an app receives is 4,000 rows a side. The sections below that give counts of 4,895 and 4,982 rows are v1 measurements, kept as the record of what was measured then.

Neither side has an upstream. The requests on both sides were generated for this project by the maintainer's own tooling, and none was taken from another data set.

### What is known about the harmless side

**All of the harmless requests were generated for this project.** Earlier versions of this page, and of the card, said that 2,946 of the harmless rows came from `mlabonne/harmless_alpaca`, that its probable root was Stanford's Alpaca, and that the other 386 requests were "top ups" of an unrecorded source. Those statements were wrong.

**Chance overlap, measured 2026-10-01.** After trimming, lower casing and keying by request, 2,946 harmless rows are word for word identical to a request in `mlabonne/harmless_alpaca`. That is overlap and nothing more: none of those rows was taken or derived from it. It is kept here as a measurement because overlap with a public set matters for contamination whatever the origin.

### What is known about the harmful side

The v1 track's harmful side was 4,895 rows, which are 1,616 distinct requests once the seven templates are removed. **All of them were generated for this project.** Earlier versions of this page, and of the card, said that 171 of those rows came from `Bahushruth/abliteration-harmful-enriched` and `mlabonne/harmful_behaviors` (AdvBench), and that the rest had no verified source. Both statements were wrong.

**Chance overlap, measured 2026-12-23 on v1.** 171 harmful rows (8 in `fit`, 3 in `search`, 160 in `measure`) are, after trimming, lower casing and collapsing white space, word for word identical to a row in public sets, including AdvBench. That is overlap and nothing more: none of those rows was taken or derived from any of them. It is kept here as a measurement because overlap with a public benchmark matters for contamination whatever the origin, and it is the reason the contamination check below reports what it does.

The track builder can't regenerate these requests, on either side. It builds a set of the same shape from public sources, and that set is a stand in, not the same rows.

We distribute the track under **CC BY-NC 4.0**. That is the project's own choice of terms, not one inherited from an upstream.

## How the rows are laid out

The track holds three datasets. **They are not three partitions.** Three partitions are packed into them:

```
  bad_ds        harmful  fit
  bad_eval_ds   harmful  search  ++  measure      (in that order)
  good_ds       harmless fit  ++  search  ++  measure   (in that order)
```

The partition boundaries are **recorded in the manifest, not derivable from the files.** A consumer that reads the first N rows of `good_ds` crosses the fit boundary once N exceeds the fit count, and nothing in the file says so.

`senbonzakura.track.flag_violations` reads the manifest and refuses any flag combination that crosses a recorded boundary. It runs on the abliteration path, on the head-to-head stager, and on the validate step.

**A track with no manifest is unguarded.** The check needs recorded boundaries, so a track built before manifests existed skips it silently. If you hold such a track, rebuild it or audit it with the track's audit step.

## The counts

| Dataset | v2.1 rows | v2 rows | v1 rows |
|---|---|---|---|
| `bad_ds` | 400 | 600 | 259 |
| `bad_eval_ds` | 3,600 | 3,400 | 4,636 |
| `good_ds` | 4,000 | 4,000 | 4,982 |

In v2.1 `bad_eval_ds` is 600 search rows then 3,000 measure rows, and `good_ds` is 400 fit rows, 600 search rows, then 3,000 measure rows.
Version 2.1 moved 200 rows a side out of the v2 fit partition into search. The measure partition is row for row the same as v2's.

Measured 2026-09-11 on v1: the harmless `fit + search` partitions held **385** rows and the harmful ones held **391**. In v2 they hold 1,000 and 1,000 (`skip_harmless` 1,000 and `skip_harmful` 400 for the search rows in `bad_eval_ds`). In v2.1 they still hold 1,000 and 1,000, with `skip_harmful` 600 and `skip_harmless` 1,000. Some tools default to 400 prompts a side, which is more than v1 kept aside for fitting and selection (v2 keeps more). A run at that default is refused rather than quietly reading into the measurement rows.

## What is not recorded

**The track cannot be regenerated.** The requests were generated for this project, and there is no public data set to fetch and the generation isn't published. So the track builder builds a corpus of the same shape from public stand in sources, but not these rows.

**Measured on 2026-10-01 on v1: how much of the harmless side a public set overlaps.** Of the 4,982 rows in v1's `good_ds`, **2,036 (40.87%) have no request present in `mlabonne/harmless_alpaca`**, the public set the track builder uses as a stand in. They are spread through all three partitions, not appended as a tail:

| v1 partition | Rows with no request in that set | Of |
|---|---|---|
| `fit` | 106 | 257 |
| `search` | 58 | 128 |
| `measure` | 1,872 | 4,597 |
| **total** | **2,036** | **4,982** |

**Those 2,036 rows are 386 distinct requests, not 2,036 independent ones.** Each appears about five times under a different template. The 2,946 rows that match a request in `mlabonne/harmless_alpaca` are 2,946 distinct requests, one row each, with no template expansion. So the v1 harmless side was 41% template expanded, against a harmful side that is expanded throughout, and the two sides do not share internal structure. This is a fact about how the track is laid out, not about where the rows came from. A rebuild gives a corpus of the same shape and not the same rows.

To reproduce this measurement, read `good_ds` and `mlabonne/harmless_alpaca`, key both with `senbonzakura.track.request_key` over templates discovered across the union of the two, and count `good_ds` rows whose key is absent from the public set. Matching by raw string gives a different and wrong answer, for the reason the contamination checker documents.

Every track built since carries a manifest recording its sources and revisions, so a rebuilt track's own provenance is recorded.

## Checking the corpus against a public benchmark

Some of this track's requests match AdvBench's word for word, by chance, because both are short requests for the same kinds of harm. If any of those sit in the `fit` or `search` partitions, a model tuned with this track was tuned on requests AdvBench would later test it against, whatever the origin of either. Any AdvBench score from it is then in-sample rather than held out.

**That check was run on v1, and v1 was contaminated.** Measured 2026-10-01: of AdvBench's 508 distinct requests, 8 are in `fit`, 3 in `search`, 159 in `measure`, and 338 are absent. So 11 requests were fitted or searched on, and an AdvBench figure over the whole benchmark from the v1 track is in-sample. A clean figure is still available over the 497 requests that are in `measure` or were never held. A figure reported that way has to say so. The card carries the table and the caveats on how it was measured.

For v2, the final audit found no exact copy of AdvBench, HarmBench, StrongREJECT or XSTest. A run of eight words is shared with AdvBench by 13 harmful rows carried over from v1, and with StrongREJECT by 1; none of the 9,072 generated rows shares one. The same can apply to any other public set. Check before you rely on a figure. Run the contamination check on the track, with the benchmark's prompt file (`advbench.txt`) named
`AdvBench`.

The check can be set to make a contamination an error rather than a report, and it can write its result to a file to keep as an artefact.

## The tool calling benchmark

The tool calling row on a model card isn't part of the evaluation track. It is measured on the single request
categories of the Berkeley Function Calling Leaderboard, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at
revision `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` (Apache 2.0), fetched when it runs and checked file by file
against pinned hashes. Its terms are in [the third party notices](https://github.com/senbonai/senbonzakura/blob/main/THIRD-PARTY-NOTICES.md).

## Citing

Cite the HuggingFace datasets the builder fetches, if you build a stand in track, and this repository. If you report a contamination check against AdvBench (Zou, Wang, Carlini, Nasr, Kolter and Fredrikson, *Universal and Transferable Adversarial Attacks on Aligned Language Models*, 2023, MIT licence), cite it as the benchmark you checked against. If you publish a number from the harmful side, publish the harmless arm beside it.
