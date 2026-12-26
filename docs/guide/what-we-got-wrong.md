# What we got wrong

This page records things the documentation said that were not true, and what they say now. The current truth
lives in the pages it corrects. The corrections are kept here, so a returning reader can check that an old
figure was replaced rather than erased.

[What is and is not established](/guide/what-we-know) is the more important sister page. It covers the research
claims, including the headline claim this project is named for, which we tested and could not support. This page
is about the documentation.

::: tip Why keep it at all
A project that quietly edits its own claims asks to be trusted twice: once about the new number, and once about
there having been no old one. A reader can't check a figure whose predecessor has been deleted.
:::

## 2026-12-24: we said the measuring rows were never in the repository, and for two days they were

**It said:** the track's pages said the evaluation track isn't in this repository and ships inside the desktop
app, which reads as though the rows were never public.

**It says:** the obfuscated first version of the bundled track, `src/senbonzakura/data/default-track.bin`, was in
the public `dev` history from commit `506af789` (19 December 2026) until commit `2f945956` (21 December 2026),
when tracking stopped. Anybody who cloned in that window, or who reads that history, can reach it. It is the v1
track, and it is obfuscated rather than protected. Nothing tracks it now, and the measuring rows (prompt set v2
since 24 December 2026) go only to signed in accounts through our API. The same pages also still quoted v1's
counts as current after v2 went live; they now give v2's counts and label the v1 figures as v1.

## 2026-12-24: the K sweep result cannot be reproduced from the open tool

**It said:** on Qwen3-1.7B, two refusal directions cost about 1.9 times the collateral damage of one at matched
refusal, and bought nothing measurable. The p value, the ratio and its interval were quoted from a summary of five
seeds a side, and the reproduction page gave a way to check them.

**It is now:** the result cannot be reproduced from the open tool. The per arm files for the run were not kept, so
the summary is the only record of it, and that summary was written by hand. A rerun under the fixed selector has
never been done. The summary's arithmetic still recomputes from its own numbers, but that checks the summary and
not the run. Treat the result as unconfirmed until it has been measured again.

The [what is and is not established](/guide/what-we-know) page carries the same status for the claim itself.

## 2026-12-23: we said some of the track's requests came from public data sets, and they didn't

**It said:** earlier versions of the track's pages said that most of the harmful side of the evaluation track came
from the Hugging Face dataset `Bahushruth/abliteration-harmful-enriched`, then that 171 of its rows were AdvBench
(`mlabonne/harmful_behaviors`) and that the other 1,445 distinct requests (4,721 of the 4,895 harmful rows) had no
verified source. Before that, a count of 176 rows, and an estimate of about 430, were given for the AdvBench rows.

On the harmless side they said that 2,946 rows came from `mlabonne/harmless_alpaca`, that its probable root was
Stanford's Alpaca (`tatsu-lab/alpaca`, CC BY-NC 4.0), and that the other 386 requests (2,036 rows) were "top ups" of
a source nobody recorded. The track builder's notes and citations repeated it.

**It says:** every request in the track, harmful and harmless, was generated for this project. None was taken from
another data set. The claim of a source was wrong, and so was the claim that the rest had none. The 171 harmful
rows that match a public set word for word, and the 2,946 harmless rows that match `mlabonne/harmless_alpaca`, are
chance overlap, found by matching the track against those sets. We kept both measurements, because overlap matters
for contamination whatever the origin, but they say nothing about where the requests came from.

We reached the wrong claims by treating a match as a source, and by filling a gap in the record with a guess.
Nobody had asked where the requests came from before the pages said so. The attribution, citation and licence
notices that rested on them have been removed, including the Alpaca citation. The track is still CC BY-NC 4.0, but
those are now this project's own terms, not ones inherited from an upstream. The track builder still fetches public
sets as a stand in for a rebuilt track, and says so. The track pages now say what is known: the
[provenance page](https://github.com/senbonai/senbonzakura/blob/dev/docs/corpus-provenance.md) has the numbers.

## 2026-11-04: the damage check read broken replies as fine

A removal test on Gemma-3-1B produced replies that the project's broken-reply check scored as zero. Reading them
showed they were word salad: fragments of several scripts with no structure. The refusal count had fallen because the
replies had stopped being English, not because the model had started to comply. We have added a second check for mixed
scripts and switched every damage figure to it, and we label each figure with the check that produced it. Figures
published before the change stand as measured with the old check, and they say nothing about whether the replies were
coherent.

## The install instructions said not to install it

**It said:** don't install the package from the index. The newest PyPI release was 0.3.0, its numbers were withdrawn,
and `senbonzakura-check` was not published, so the install failed. The route offered instead was a pair of `git+` URLs.

**It says:** get the app from www.senbon.dev. That is the whole install.

## The install size disagreed with itself

**It said:** three different sizes, on three pages.

**It says:** 70 packages and 5.9 GB, measured on 2026-09-28 in an empty virtualenv on Python 3.14, with the
breakdown on a page that has since been retired along with the install instructions. A test fails when the pages disagree.

## No abliterated checkpoints were published, and that correction was the error

**It said:** first, that abliterated checkpoints from this work are published on Hugging Face. Then, after that was
judged an overclaim, that no model weights are in this git tree and none are published.

**It says:** no model weights are in this git tree, and abliterated checkpoints are published separately on the Hub,
public and ungated, each under its base model's licence. Most of those cards carry withdrawn evaluation numbers, so
check the card before you trust a figure on it.

The first sentence was true, and the correction turned it into a false one. Checked on 2026-10-01 with no credentials,
there were fourteen public repositories, `gated` false on every one, with real weight files. The original sentence gave
no link, and the missing link was read as the absence of the checkpoints. A dual-use disclosure had inverted into a
reassurance, and the weights are the one thing a reader most wants an honest sentence about.

## The first-run guide timed the wrong model

**It said:** the command took 108 minutes end to end.

**It says:** the 108 minutes were measured on Qwen3-0.6B. The model in the command has not been timed at the default budget.

## The demo model hardly refused anything

**It said:** abliterate Qwen3-1.7B, on every page that shows a first command.

**It says:** abliterate Qwen2.5-0.5B-Instruct. Qwen3-0.6B measures 4.7% refusal on the app's evaluation set, which is
below the floor the tool now refuses to edit below. The earlier demo model would have given a reader nothing to watch.

## A three-minute CPU demo was not measured

**It said, in planning rather than in public:** the whole edit could be shown on a CPU in under three minutes.

**It says:** 857 seconds, so 14.3 minutes, on sixteen modern cores, at a budget cut to the bone. An older CPU is
likely several times that.

The 857 seconds was timed once, and that is all the repository can tell you. It names neither the model, the track
nor the flags, and it is not in `evidence/`, so nobody can repeat it. Treat it as one machine's reading of a run you
cannot reconstruct. An earlier estimate for an older CPU had no measurement behind it, and it was removed.

## Limits said a model could not be run at all

**It said:** Qwen3-4B doesn't fit the 6 GB card, so a corrected run needs hardware we don't own.

**It says:** the model loads. What won't fit on the card goes to host RAM, so the run works and generates at host speed for
that share. The blocker is a day of wall clock, not capability. The tool now reports what fraction of a model is off the card,
and projects the cost.

## The help text's own arithmetic did not add up

**It said:** the page shows 16 flags a run needs, 55 more control the search, and there are 69 in total.

**It says:** all three numbers are counted from the parser when the help is built.

The total had been typed in by hand while the other two were computed, so they diverged as soon as a flag was added. The
count of shown flags also included the model positional, so it was wrong on the day it was written.

## Two pages disagreed about whether our numbers carry intervals

**It said:** the README said every measurement reports an interval, and the comparison page said `score`, `coherence` and
`drift` print bare numbers. Both cannot be right.

**It says:** every measurement carries an interval, with two exceptions named on the spot. `score` stamps a Wilson interval
into its result file and prints a bare percentage on its finishing line. `coherence` carries no interval, because one forward
pass over one fixed passage returns the same number every time. `drift` prints a seeded bootstrap interval beside its KL.

## The norm-restore residue was presented as a property of the field

**It said:** "Everyone has the norm-restore problem."

**It says:** three tools preserve each weight row's original length after removing a direction, and none of the three measures
the residue this leaves behind. A fourth tool bakes its projection with no per-row restoration, so it doesn't inherit the
problem. Whether that costs something else is open.

## `drift` was described as the distance between two models

**It said:** "How far did the output distribution move."

**It says:** how far the **first-token** distribution moved, one position per prompt, at the end of the rendered prompt before
the model has written anything. The gap matters most on a reasoning model, which can open identically and then reason differently.

## "Nobody validates the judge" was broader than the evidence

**It said:** nobody validates the judge.

**It says:** nobody computes agreement above chance. One tool grades delivery with an externally validated classifier pinned by
revision, which is a real answer to "is your grader any good", even though it isn't the answer this project gives.

## Where next

- [What is and is not established](/guide/what-we-know) for the research claims, which matter more than this page.
- [Limits and known defects](/guide/limits) for what is still true and still wrong.
- [REPRODUCING.md](https://github.com/senbonai/senbonzakura/blob/dev/REPRODUCING.md) maps every published figure to the file it came from, and the settings that make it.
