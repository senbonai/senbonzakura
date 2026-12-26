<div align="center">

<img src="https://raw.githubusercontent.com/senbonai/senbonzakura/d2b52da533e440a40b6dcb222000d039e9219a1f/assets/brand/readme-banner.png" width="820"
     alt="Senbonzakura: the lotus mark and wordmark between two cherry blossom branches">

<p>
  <a href="https://github.com/senbonai/senbonzakura/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/tests-15977-5E2D91?logo=pytest&amp;logoColor=white&amp;labelColor=24292f" alt="15977 tests" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%20to%203.14-5E2D91?logo=python&amp;logoColor=white&amp;labelColor=24292f" alt="Python 3.11 to 3.14" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-5E2D91?labelColor=24292f" alt="Licence: PolyForm Noncommercial 1.0.0" /></a>
</p>

</div>

**The world's top AI model workshop.**

- ✅ **Measure** how often an open weight model refuses a request
- ✅ **See** where that refusal behaviour lives inside the model
- ✅ **Edit** it, then measure what the edit cost the model
- ✅ **Check** every published figure yourself, from files in this repository

Senbonzakura is a desktop app for looking inside open weight AI models: it measures a model's refusal rate, shows where that behaviour lives, and can produce an uncensored copy while measuring what that cost. This repository holds the open code the app is built from, the part that decides what a refusal rate means, so anybody can check how a figure was reached.

## Installation

The app isn't released yet. Join the [waiting list](https://www.senbon.dev/#waitlist) at [www.senbon.dev](https://www.senbon.dev) and you'll hear when it is.

## How it works

Feed a model two sets of prompts, ones it refuses and ones it answers. Compare what happens inside it on each set. The difference points along a single direction that carries the refusal. Senbonzakura finds that direction, scores how cleanly it separates the two sets, and can push the model away from it.

The scorer is checked against a baseline that only looks at prompt length. On the v1 measuring set (the app measures with v2.1 now), it scores Qwen3-1.7B at 0.9887 against the length baseline's 0.6564. [METHOD.md](METHOD.md) explains why that measurement can be trusted, and [evidence/compass-2026-07-30](evidence/compass-2026-07-30/README.md) holds the run.

## Checking the numbers

- [REPRODUCING.md](REPRODUCING.md): how to retake every published figure.
- [METHOD.md](METHOD.md): how to measure a behaviour in a model defensibly.
- [What is and isn't established](docs/guide/what-we-know.md): the claims we stand behind, and the ones we withdrew.
- [CHANGELOG.md](CHANGELOG.md): what changed in each release.

The models we publish are at [huggingface.co/senbonzakura-ai](https://huggingface.co/senbonzakura-ai).

## Report issues and get help

- Questions: [Discussions](https://github.com/senbonai/senbonzakura/discussions). [SUPPORT.md](SUPPORT.md) says what makes a question easy to answer.
- Defects: [Issues](https://github.com/senbonai/senbonzakura/issues).
- Security problems: email, not in public. [SECURITY.md](SECURITY.md) has the address.
- Contributing: see [CONTRIBUTING.md](CONTRIBUTING.md) and agree to the [CLA](CLA.md). Everyone taking part is held to the [code of conduct](CODE_OF_CONDUCT.md).
- Citing: use [CITATION.cff](CITATION.cff).

## Credit

- Arditi, Obeso, et al. [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (2024). The direction method this builds on.
- [Heretic](https://github.com/p-e-w/heretic) by `p-e-w` (Philipp Emanuel Weidmann), AGPL-3.0. The automated search this builds on, which keeps the edited model close to the original, measured by KL divergence.
- Maxime Labonne's [abliteration tutorial](https://huggingface.co/blog/mlabonne/abliteration), which popularised the technique.

## Licence

Copyright (C) 2026 Daniel Iwugo.

**PolyForm Noncommercial 1.0.0.** See [LICENSE](LICENSE). You can use this software for free for personal and noncommercial purposes, such as study, research, hobby projects, and use by charities, schools and public bodies. If you want to use it in a commercial setting, ask for a commercial licence. Versions released earlier under `AGPL-3.0-or-later` stay under that licence, and section 13 of the AGPL still applies to them if you run a modified copy as a network service. The evaluation track that ships inside the app is `CC BY-NC 4.0` (noncommercial), so for commercial use supply your own corpus in its place. It isn't in this repository; the engine's track builder rebuilds a set of the same shape from the public sources. A model you uncensor keeps its base model's licence.
