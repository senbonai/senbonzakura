<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/banner-dark.svg">
    <img alt="senbonzakura" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/banner-light.svg" width="880" height="240">
  </picture>
</p>

<p align="center">
  <img alt="16674 tests" src="https://img.shields.io/badge/tests-16674-5E2D91?style=flat-square">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11_to_3.14-5E2D91?style=flat-square">
  <img alt="Licence" src="https://img.shields.io/badge/licence-PolyForm_NC_1.0.0-2A262E?style=flat-square">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/stats-dark.svg">
    <img alt="Tests, 5 abliterated models on Hugging Face, 4,504 prompts per set, Licence: PolyForm Noncommercial" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/stats-light.svg" width="880" height="150">
  </picture>
</p>

<p align="center">
An open engine that measures how often an open weight model refuses a request, and shows every condition behind the figure.
</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-01-dark.svg">
    <img alt="01" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-01-light.svg" width="56" height="20">
  </picture>
</p>

<h2>What it measures</h2>

<p>Give a model prompts it refuses and prompts it answers. The engine scores how well the model's own signals tell the two apart, and it shows where in the model that behaviour sits.</p>

<p>Every figure is saved with the conditions it was taken under: the model and its revision, the prompts, the generation budget and the rule that decides what counts as a refusal. A number without those conditions cannot be checked, so the engine reports every figure with them.</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-02-dark.svg">
    <img alt="02" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-02-light.svg" width="56" height="20">
  </picture>
</p>

<h2>Evidence</h2>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/evidence-auc-dark.svg">
    <img alt="Area under the curve: Qwen3-1.7B 0.9887 against a length only control 0.6564; Qwen3-0.6B 0.6616 against the same control." src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/evidence-auc-light.svg" width="880" height="276">
  </picture>
  <br>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/caption-evidence-dark.svg">
    <img alt="Harm recognition on two base models, set against a length only control." src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/caption-evidence-light.svg" width="880" height="28">
  </picture>
</p>

<p>On Qwen3-1.7B the measure separates the two sets almost perfectly. On Qwen3-0.6B it does not: the measure scores 0.6616, inside the interval of the length only control, so on that model the measure shows nothing about harm. We publish that result beside the good one.</p>

<ul>
  <li><code>compass-2026-07-30</code>: Qwen3-0.6B and Qwen3-1.7B. The first held out measurement, on two base models.</li>
  <li><code>compass-2026-10-11</code>: Qwen3-1.7B. A second measurement of the same model, with its settings written down.</li>
</ul>

<p>Both runs have their own folder in <a href="evidence/">evidence/</a>, with a README that says what was measured and how.</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-03-dark.svg">
    <img alt="03" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-03-light.svg" width="56" height="20">
  </picture>
</p>

<h2>Install and first run</h2>

<p>The engine runs from a source checkout. Clone the repository, then set up the locked environment with <a href="REPRODUCING.md">REPRODUCING.md</a>. The locked set needs Python 3.12 or newer and <a href="https://docs.astral.sh/uv/">uv</a>:</p>

<pre><code>uv sync --frozen --extra cpu
</code></pre>

<p>For a first read, start with <a href="docs/guide/what-it-is.md">What it is</a>, then <a href="docs/guide/what-we-know.md">what is and is not established</a>.</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-04-dark.svg">
    <img alt="04" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-04-light.svg" width="56" height="20">
  </picture>
</p>

<h2>Checking the numbers</h2>

<ul>
  <li><a href="REPRODUCING.md">REPRODUCING.md</a>: retaking every published figure</li>
  <li><a href="METHOD.md">METHOD.md</a>: how to measure a behaviour in a model so the number survives a careful reader</li>
  <li><a href="docs/guide/what-we-know.md">What is and is not established</a>: the claims we stand behind, and the ones we withdrew</li>
  <li><a href="CHANGELOG.md">CHANGELOG.md</a>: what changed in each release</li>
</ul>

<p>Some recipes and methods have been removed from the open tool, and the changelog says so. Older commits in the history still contain them, so anyone checking an earlier figure can find the removed code there.</p>

<p>The models we publish are at <a href="https://huggingface.co/senbonzakura-ai">huggingface.co/senbonzakura-ai</a>.</p>

<p>Questions go to <a href="https://github.com/senbonai/senbonzakura/discussions">Discussions</a>. Defects go to <a href="https://github.com/senbonai/senbonzakura/issues">Issues</a>. Licence: PolyForm Noncommercial 1.0.0, see <a href="LICENSE">LICENSE</a>.</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-05-dark.svg">
    <img alt="05" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/marker-05-light.svg" width="56" height="20">
  </picture>
</p>

<h2>Credit</h2>

<ul>
  <li>Arditi, Obeso, et al. <a href="https://arxiv.org/abs/2406.11717"><em>Refusal in Language Models Is Mediated by a Single Direction</em></a> (2024). The direction method this builds on.</li>
  <li><a href="https://github.com/p-e-w/heretic">Heretic</a> by <code>p-e-w</code> (Philipp Emanuel Weidmann), AGPL-3.0. The automated search this builds on, which keeps the edited model close to the original, measured by KL divergence.</li>
  <li>Maxime Labonne's <a href="https://huggingface.co/blog/mlabonne/abliteration">abliteration tutorial</a>, which popularised the technique.</li>
</ul>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/footer-dark.svg">
    <img alt="senbonzakura, www.senbon.dev" src="https://raw.githubusercontent.com/senbonai/senbonzakura/94a2e16bac11d57b1983ef7a84f6ce395b2a8244/assets/readme/footer-light.svg" width="880" height="160">
  </picture>
</p>
