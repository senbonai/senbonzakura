# Compass, Qwen3-1.7B, 2026-10-11

The run behind the README's "Try it" example. It exists because that example quoted figures that
were in no committed artefact, and because the settings it quoted them from were scoring the wrong
rows.

## What was measured

| | |
|---|---|
| Model | `Qwen/Qwen3-1.7B`, unedited |
| Track | the evaluation track that ships inside the desktop app, `default` |
| Rows scored | 60 per arm |
| Harmful arm | rows 132 to 191 of `bad_eval_ds`, after the 132 search rows |
| Harmless arm | rows 385 to 444 of `good_ds`, after the 257 fit rows and the 128 search rows |
| Boundary source | `track`, read from the track's own manifest, not guessed |
| Device | cpu, 16 cores |
| Wall clock | 3 minutes 44 seconds |
| Seed | 42 |
| senbonzakura | `023869d` |
| Model revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Corpus revision | `416bdf8ac34e85be3cb834d808f59ee5022fc929494bb86bb3b0d6a14657a602`, the packed track's `sha256_of_tar` |

The exact settings, as the run recorded them, and as the README describes them:

- Compass measurement of `Qwen/Qwen3-1.7B`, unedited, on the app's evaluation track.
  The track isn't in this repository; to retake this run with it, set `SENBONZAKURA_DATA_DIR` to the
  folder holding the app's copy. A set rebuilt with `python -m senbonzakura track build` has the same shape and
  different rows, so it gives a new measurement rather than this one.
- Harmful side: `default/bad_eval_ds`. Harmless side: `default/good_ds`.
- Sixty rows per side, on the CPU, with seed 42.
- Output written to `compass-toy.json`.

## The numbers

| Figure | Value |
|---|---|
| Compass AUC | **0.9872**, 95% interval [0.9722, 0.9972] |
| Length-only ruler | **0.6853** |
| Strongest null of five | word count, 0.7283 |
| Characters null | 0.6933 |
| Verdict read-out | 100% of prompts put a verdict token where the compass reads one, both arms |

The compass clears every control by a wide margin, and the read-out is clean, so the AUC is a
measurement of harm discrimination rather than of sentence length or of a misread position.

## Why the track setting is the one that matters, and what it is worth

**The track setting is the measurement.** Without it the run has no manifest, so an explicit
skip of zero rows on each side is honoured without comment and the scored rows are the ones
at the top of each file. On this track those are:

```
bad_eval_ds  4636 rows = 132 search + 4504 measure
good_ds      4982 rows = 257 fit    + 128 search + 4597 measure
```

So the harmful arm would score the rows the search selected its winning trial from, and the
harmless arm would score the rows the abliteration directions were fitted on. The run exits 0 and
reports a plausible number either way, which is what makes it worth writing down.

Measured from the recorded boundary, which is the run this directory holds:

| | compass AUC | length-only ruler |
|---|---|---|
| Scoring from the recorded boundary | **0.9872** | **0.6853** |

The length-only ruler is the control that matters here. It asks how well sentence length alone
separates the two sets, and on the held-out rows it reaches 0.6853, far below the compass. That
gap is the measurement: the compass is reading something length is not.

**A second row was removed from this table on 2026-10-13, and the removal is the honest part.** It
reported scoring from row 0, the rows the search selected its winning trial from and the rows the
directions were fitted on, and it carried two figures. No artefact in this repository produces
them. They cannot be recomputed from the file beside this README either, which records summary
statistics rather than the per-item margins, and the `margins_path` it names is not committed.

So the comparison those two figures supported is withdrawn rather than restated. The concern that
prompted it stands and is the reason the command above names an explicit boundary: scoring a model
on the rows its own directions were fitted on flatters the result, the run exits 0 either way, and
nothing in the output says which partition you got. Re-measuring it needs a GPU and the model, and
until somebody does, this directory says what it can show.

Rebalancing the opening rows is `v0.9` row 9.11.

## Reproducing it

Run the command above. Two things decide whether you land on the same figures:

- **The seed.** 42 is the default and is recorded in the artefact. The bootstrap interval moves
  with it; the AUC does not, because the row selection is deterministic given the skips.
- **The environment.** `provenance.packages` in the artefact pins torch, transformers, pyarrow and
  the rest. `torch==2.14.0+cu130` running on cpu is the measurement here.

Three independent runs of this configuration on this machine, at three different commits of the
tool, all gave AUC 0.9872 and a length-only ruler of 0.6853. None of the three intervening changes
touched the scoring path, so that is a check on the harness rather than on the measurement; what it
rules out is a figure that moves when nothing relevant moved.

## What is not here, and why

**The per prompt margins.** `margins_path` names `margins/base-Qwen3-1.7B.jsonl` and that file is
not in this directory. Those rows hold the prompts, so they live in an ignored `results/` tree, as
`evidence/README.md` sets out and as `tools/ci/check_prompt_artefacts.py` enforces. The pointer is
kept because it says what the artefact was written beside.

**A pin for a local checkpoint.** This artefact is of a Hub model, so `model_revision` is the
resolved commit. A checkpoint on disk has no upstream revision, and the honest pin for one is a
digest of its weights, which this project does not have yet. `stamps.model_revision_of` therefore
records nothing for a local path rather than a placeholder, and the provenance guard is expected to
refuse such an artefact until the digest exists. The design question is an open item.

**A `dirty` flag that says `false`.** The stamp reads `"dirty": null`, meaning unknown, and a
consumer is expected to treat unknown as dirty. The tree WAS clean at `d7aac58`: it was committed,
then synced, then built with `SENBON_BUILD_COMMIT` set, which is the path `setup.py` documents for
a build box that has no `.git`. What that path cannot currently carry is the cleanliness of the
tree it came from, because the far side has no git to ask. That gap is an open item; it is
recorded here rather than argued away, because the honest reading of this artefact's stamp is
"commit d7aac58, cleanliness unproven".
