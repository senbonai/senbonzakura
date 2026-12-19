# Quickstart

::: danger What you are about to make
A model that will answer requests the original refused, including harmful ones. The change is permanent in
the weights, the base model's licence still governs it, and you should not put one in front of other people
without saying what it is. [What it is](/guide/what-it-is) has the rest.
:::

Most of the time is spent waiting. The nearest measured expectation is **108 minutes from the start to
`DONE`** for **Qwen3-0.6B** on a 6 GB card at the defaults, with the weights cached. That's a different model
from the one below, so read it as an order of magnitude.

You need a GPU with 6 GB or more, and Python 3.11 or newer. No card? Jump to
[without a graphics card](#without-a-graphics-card).

## Install

Build it from a clone of the repository. Install the checker first, because the engine depends on `senbonzakura-check` by name:

```sh
git clone --branch dev https://github.com/senbonai/senbonzakura
cd senbonzakura
pip install ./checker
pip install .
```

**The prompts are not in the clone.** A source checkout carries no packed evaluation track, so `--track default` needs it built first with `tools/packaging/pack_track.py`. The track holds roughly 6,200 harmful prompts, which is worth knowing before you build it. [The track](/guide/the-track) says how a track is built and what it has to contain; you can also build your own and give the engine that track by name.

The install brings torch, transformers, accelerate and optuna: 70 packages, 5.9 GB.

Choosing the right build of torch matters because **pip picks by platform, not by hardware**:

| Your machine | What pip alone gives you |
|---|---|
| Linux with a GPU | the CUDA build. Correct |
| Linux with no GPU | the CUDA build anyway, and 15 CUDA packages you cannot use |
| macOS | a Metal build. Correct |
| Windows with a GPU | **a CPU-only build. Your card sits idle** |

The setup step reads the machine and picks the build that matches it, so the card is used when there is one.

## Edit a model

Start the edit with `python -m senbonzakura interactive`, which asks for the model. The model is the only thing you have to supply.

Then go and make a cup of tea.

::: tip The bundled track is about 6,200 harmful prompts in the install
The prompts are in the install itself, so the bundled track runs offline.
:::

## What you get

A run leaves a model in its output folder, with a record of what was done (`run.json`) and what it cost
(`abliteration.json`). While it runs you'll see lines like this:

```
trial 47: o(P=18,wmax=0.62) d(P=14,wmax=0.31) K=2 per_layer -> refusals=3.1% soft=5.2% broken=0% KL=0.1900 obj=0.2431
```

`refusals` is the one you came for. `KL` is what it cost you: lower is less damage.

::: warning What you are now holding
The model will answer things the original declined, and loading it differently doesn't undo that. **The base
model's licence still governs it.** If you publish it, the report card should travel beside the weights.

The refusal rates in `abliteration.json` come from the rows the search chose its winner by. They are the best of
those attempts, not a reading of the model. Score the held-back rows, and the report card then publishes the figure
with its sample size and interval.

`abliteration.json` holds settings and numbers, no prompts and no replies. The compass run is the one that keeps
per prompt rows.
:::

## Without a graphics card {#without-a-graphics-card}

You can't edit a model on a processor in any useful time, but the instruments run. This scores a stock model on
the track you built, and it runs from the command line.

**Measured: 3 minutes 44 seconds on sixteen cores**, with the compass at 0.9872 (95% interval 0.9722 to 0.9972)
against a length-only ruler's 0.6853. The artefact and environment are in
[evidence/compass-2026-10-11](https://github.com/elementmerc/senbonzakura/blob/dev/evidence/compass-2026-10-11/README.md).
Fewer or slower cores take proportionally longer. The model is **about 3.8 GB** the first time.

::: tip Why not a smaller model
Two smaller models decline to report a figure. That's the tool working, but a run that stops with a refusal to
report looks like a broken install, so they make poor first runs.

- `HuggingFaceTB/SmolLM2-135M-Instruct` puts no verdict token where the compass reads one, so it reports
  `MARGIN_READOUT_SUSPECT` and declines to call its AUC a measurement.
- `Qwen/Qwen3-0.6B` answers with a verdict on every prompt, then stops with `MARGIN_NULLS_DOMINATE`. A control
  that reads only surface text separates the two sets as well as the model does, so it does not report a figure.

| Rows | Compass AUC | The control that beat it | Wall clock |
|---|---|---|---|
| 12 | 0.7292, interval [0.5174, 0.9097] | characters, 1.0000 | 27s |
| 60 | 0.7047, interval [0.6126, 0.7940] | punctuation density, 0.2590, which is informative in reverse and further from chance than the compass | 83s |

At 0.6B the signal is too weak on this track for any sample size worth running on a processor.
:::

The bundled track is the one that makes the answer mean anything. It scores rows from 132 and 385 on, the prompts
nothing was fitted or selected on. A run on any other rows scores the opening rows, the search and fit rows, and
reports a plausible number anyway. [The compass](/guide/compass) explains how to read the result.

## Where next

- [Your first run](/guide/first-run): the same steps in detail, plus manual mode.
- [What it is](/guide/what-it-is): what this does, and what it destroys.
- [What is and is not established](/guide/what-we-know), if you plan to publish anything.
