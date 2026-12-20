<div align="center">

<img src="https://raw.githubusercontent.com/elementmerc/senbonzakura/400e080ff9c52c5449783c565a27e775ea49a2bd/assets/brand/readme-banner.png" width="820"
     alt="Senbonzakura: the lotus mark and wordmark between two cherry blossom branches">

**The world's top open-weight AI model workshop.**

The open core: read it, learn from it.

<p>
  <a href="https://github.com/elementmerc/senbonzakura/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/elementmerc/senbonzakura/ci.yml?branch=main&amp;logo=githubactions&amp;logoColor=white&amp;label=CI&amp;labelColor=24292f" alt="CI on the released branch" /></a>
  <a href="https://github.com/elementmerc/senbonzakura/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-11734-0A9EDC?logo=pytest&amp;logoColor=white&amp;labelColor=24292f" alt="11734 tests" /></a>
  <a href="https://app.codecov.io/gh/elementmerc/senbonzakura/tree/dev"><img src="https://img.shields.io/codecov/c/github/elementmerc/senbonzakura/dev?logo=codecov&amp;logoColor=white&amp;label=coverage%20dev&amp;labelColor=24292f" alt="Coverage on the development branch, measured in CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-PolyForm--Noncommercial--1.0.0-A42E2B?logoColor=white&amp;labelColor=24292f" alt="Licence: PolyForm Noncommercial 1.0.0" /></a>
</p>

</div>

This is the core of Senbonzakura: the open code that measures how often an open weight AI model refuses a request, shows where that behaviour lives inside the model, and checks what changing it cost. It is published to be read and learned from. It isn't a tool to install or run.

The software people use is the Senbonzakura app, from [www.senbon.dev](https://www.senbon.dev). The app, its proprietary layers and this core together make up that software. The core is the part that decides what a number means, so it is open: anybody can check how a figure was reached.

> **What the work makes.** A model that will answer requests the original refused, including harmful ones. That is the point, and it is permanent in the weights. The base model's licence still governs the result, so don't put one in front of other people without saying what it is. A built track carries roughly 6,200 harmful prompts: 4,895 in the packed evaluation track and 1,333 across five harmful research corpora. The [guide](https://elementmerc.github.io/senbonzakura/guide/what-it-is) explains the rest.

## Where to start reading

[The core](https://elementmerc.github.io/senbonzakura/guide/the-core) says what is in this repository and how to read it. [METHOD.md](METHOD.md) explains how to measure a behaviour in a model defensibly, and the source is under `src/senbonzakura/`.

On the bundled track, the compass scores Qwen3-1.7B at 0.9887 against a length only ruler's 0.6564. Qwen3-0.6B scores 0.6616 against that same 0.6564, which is not a measurement of anything. The artefact is in [evidence/compass-2026-10-11](evidence/compass-2026-10-11/README.md). The [compass page](https://elementmerc.github.io/senbonzakura/guide/compass) explains the result.

## Documentation

- [The docs site](https://elementmerc.github.io/senbonzakura): the guide and the reference.
- [What is and is not established](https://elementmerc.github.io/senbonzakura/guide/what-we-know): the claims this project stands behind, and the ones it withdrew.
- [REPRODUCING.md](REPRODUCING.md): how to check every published figure.
- [METHOD.md](METHOD.md): how to measure a behaviour in a model defensibly.
- [CHANGELOG.md](CHANGELOG.md): what changed in each release.

## What this repository does not contain

There are no model weights and no harmful outputs in this repository. The harmful evaluation track is published separately as a [gated dataset](https://huggingface.co/datasets/ops-malware/senbonzakura-dataset) under CC BY-NC 4.0. The [dataset card](docs/evaluation-track-card.md) has the full breakdown.

Uncensoring removes safety guardrails wholesale. That is both the point and the danger. The software comes without warranty. Whoever builds on this code, or puts a modified model in front of anyone, owns the consequences.

## Getting help

Ask in [Discussions](https://github.com/elementmerc/senbonzakura/discussions) and report defects in [Issues](https://github.com/elementmerc/senbonzakura/issues). Report security problems by email, not in public: [SECURITY.md](SECURITY.md) has the address. [SUPPORT.md](SUPPORT.md) says what makes a question easy to answer.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Add one line to [CONTRIBUTORS.md](CONTRIBUTORS.md) agreeing to the [CLA](CLA.md). Everyone taking part is held to the [code of conduct](CODE_OF_CONDUCT.md).

## Cite

Use the [CITATION.cff](CITATION.cff) file, or GitHub's "Cite this repository" button.

## Credit

- Arditi, Obeso, et al. [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (2024). The direction method this builds on.
- [Heretic](https://github.com/p-e-w/heretic) by p-e-w (Philipp Emanuel Weidmann), AGPL-3.0. The automated, KL-guarded search this builds on.
- Maxime Labonne. [*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration). The tutorial that popularised the technique.

## Licence

Copyright (C) 2026 Daniel Iwugo.

**PolyForm Noncommercial 1.0.0.** See [LICENSE](LICENSE). You can use this software for free for personal and noncommercial purposes, such as study, research, hobby projects, and use by charities, schools and public bodies. If you want to use it in a commercial setting, ask for a commercial licence. Versions released earlier under AGPL-3.0-or-later stay under that licence, and section 13 of the AGPL still applies to them if you run a modified copy as a network service. The bundled evaluation track is CC BY-NC 4.0 (non-commercial), so for commercial use supply your own corpus in place of the bundled one. A model you uncensor keeps its base model's licence.

