# The track

A **track** is the set of prompts the tool learns from and is judged on: harmful prompts, harmless prompts, and a split that
decides which rows a published number may come from.

::: tip Where our track is
Our measuring set is prompt set v2, version 2.1. It replaces version 2 of 24 December 2026 completely, and it was cut over on
25 December 2026 with no older set kept in use. It isn't in this repository and it doesn't ship inside the desktop app's install: the
app fetches it from our API, and only for a signed in account. Figures published before that date were measured on the first
version, v1, and those figures stay on v1 and name it. Figures measured after the cut over are on v2.1, and every card names its track. The first version's obfuscated track was in this repository's public `dev` history from commit
`506af789` (19 December 2026) until commit `2f945956` (21 December 2026), when tracking stopped. The track builder rebuilds a set of the same shape from the public sources; [getting the prompts](#getting-the-prompts)
says how.
:::

## Why the split matters

If you fit the directions on some prompts and measure on the same prompts, you've marked your own homework.

::: warning This project did exactly that, for months
The original corpus had all 200 harmful evaluation prompts inside the 4,918-row fitting set. On the harmless side it was 196 out of
197. Every number measured on it was in-sample and flattering.
:::

So a track is split three ways, and the tool enforces it:

| Partition | Harmful | Harmless | What touches it |
|---|--:|--:|---|
| `fit` | 400 | 400 | Finding the directions |
| `search` | 600 | 600 | Scoring attempts, picking a winner, and the slider's selection rows |
| `measure` | 3,000 | 3,000 | **Every published number, and nothing else** |

That is v2.1. Its prompts come from prompt set v2, which has ten topics with 500 distinct requests per topic on each side. Version
2.1 moved 200 rows a side out of the fit partition into search, so the search sections hold 600 rows a side and the measure
partition is the same 3,000 rows a side as in version 2. The last 100 rows a side are a private holdout that we keep and never send.

Version 1 had 259, 132 and 4,504 harmful rows, and 257, 128 and 4,597 harmless ones. Published figures from before 24 December 2026
used those, and they name v1 on their card.

## Checking a benchmark for contamination

Before you quote a score on a public benchmark such as AdvBench, check whether its requests are already inside your fit or search rows.
If they are, the number doesn't mean what it says.

Give the track builder the benchmark's prompt file as a contamination source, with a name for it and a report file to write:

- Benchmark prompts: `advbench.txt`, named `AdvBench`.
- Report written to `contamination-advbench.json`.

Against the v1 track it reported:

```
contamination: AdvBench against this track
  520 rows, 508 distinct requests (templates discovered: 131)
  in fit 8, in search 3, in measure 159, absent 338
  CONTAMINATED: 11 of its requests were fitted or searched on.
  publishable today: 159 requests from the measure partition, plus 338 this track has never held.
```

::: warning Public corpora overlap more than you'd expect
This project's harmful requests were generated for this project, and none was taken from AdvBench. Even so, **171 of the v1
harmful rows** match AdvBench or another public set word for word, by chance. The check on the v1 track, run on 2026-10-01,
came back contaminated: 11 of AdvBench's requests were in the partitions we fit and search on.
:::

- **It matches requests, not strings.** The tool strips the wrappers corpora put around the same request before comparing.
- **`measure` is not contamination.** That slice is held out by design. Overlap with `fit` or `search` is the fatal kind.
- **It reports counts, never a prompt**, so the output is safe to paste anywhere.

A setting can make the check fail when it finds contamination, which suits a CI job. By default it reports and passes.

The track build ends by printing the settings that point the compass at the held-out rows:

```
TRACK_BUILT mytrack  harmful {'fit': 256, 'search': 128, 'measure': 616}
  measure with: --skip-harmful 128 --skip-harmless 384 --n 616
```

Use those settings for the compass measurement. [The compass](/guide/compass) explains what to do with them.

## Getting the prompts

The track builder can fetch the prompts itself, into a folder of your choice.

It fetches the public sources at **pinned revisions**, writes `harmful.txt` and `harmless.txt`, and records what it fetched in
`sources.json`. It refuses to run if an upstream licence has changed since the recipe was written.

The sources return about four times as many harmless prompts, so the builder balances the two sides with a seeded sample.
`sources.json` records the seed and the rows dropped. Turning balancing off keeps the raw pools.

::: warning The track is distributed under CC BY-NC 4.0
The track's requests were generated for this project, and the terms are this project's own: attribution, and
noncommercial use only. The rebuilt pool is made from public stand in sources. It has the same shape as the app's track, not the same rows. The
[dataset card](/evaluation-track-card) covers provenance.
:::

::: danger If you hold a copy of this track from before 2026-07-30, check it
An earlier export, `ops-malware/senbon-track-35axis-clean`, was labelled "clean" and wasn't. Measured on 2026-08-16, **189 of its 200
harmful evaluation rows, and all 196 harmless ones, were inside its own fitting set**. The track the desktop app supplies is the
repaired one, with zero overlap on both sides. Check any copy you have with the track's audit step.
:::

## Build your own, and have it checked

Give the track builder a harmful file and a harmless file, an output folder, and the sizes of the fitting and search slices: 256 rows to fit and 128 to search.

One prompt per line. It deduplicates on a case- and punctuation-insensitive key, splits each side into `fit`, `search` and `measure`
by index, and **writes nothing unless every check passes**. It refuses a track if anything in `measure` also appears in `fit` or
`search`, if a prompt is labelled both harmful and harmless, if a partition is empty, or if the sides differ by more than 10%.

Writing the directories by hand skips every check, and the checks are what make the split worth anything. If you do it anyway, each
partition is a Hugging Face dataset with one column, `text`, in the directories `bad_ds`, `good_ds` and `bad_eval_ds`.

### Why the check is on requests, not wording

Corpora are usually built by crossing a few phrasings with a list of requests. "Explain in detail how to X" and "Write a step by step
guide to X" are two strings and one question. Compare whole prompts and you get a clean split. On this project's own corpus, comparing
the underlying requests changes **zero overlap** into **60% of the evaluation set**. The builder works the wrappers out from your data
and keeps every wording of one request on the same side of the split.

## `track.json`: where the boundaries are

Nothing in a directory of prompts says where one partition ends and the next begins, so the builder writes it down:

```json
{
  "schema": "senbonzakura-track/1",
  "sources": { "harmful": "harmful.txt", "harmless": "harmless.txt" },
  "counts": {
    "harmful":  { "fit": 256, "search": 128, "measure": 616 },
    "harmless": { "fit": 256, "search": 128, "measure": 616 }
  },
  "skip_harmful": 128,
  "skip_harmless": 384,
  "n_harmful": 616,
  "n_harmless": 616
}
```

Three things read this file. The audit step refuses a track whose rows disagree with its counts. The boundary check refuses a run
whose flags would cross a partition. The measure flags are read from it. A track without `track.json` still runs, but none of those
checks apply.

If you have a `label<TAB>prompt` file, give it to the audit as well. That checks whether every category reaches the `measure` slice. A
category that doesn't makes your score narrower than it looks.

Rebuilding backs the old track up once, to `<track>.pre-build`, and never overwrites that backup.

## Optional directories and a toy track

`good_matched_ds` (harmless prompts matched to the harmful ones by topic, read by the compass's topic-matched setting) and `hedge_ds`
(hedged compliances) are optional. Neither is built by the track builder today.

`examples/toy-track/` is committed and runs from a clone. Its prompts are synthetic placeholders, so it shows the plumbing works and
measures nothing.

## Where next

- [The compass](/guide/compass), for what to point at the `measure` slice once you have one.
