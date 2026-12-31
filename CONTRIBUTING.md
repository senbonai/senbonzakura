# Contributing

Thanks for looking. This is a small project with one maintainer, so the process is short.

## Before you write code

Open an issue first if the change is more than a small fix. It saves you building something that does not fit. It is also the quickest way to find out whether the thing you want already exists under another name.

## Developer setup

This is for people working on the code. The software people use is the Senbonzakura app, from www.senbon.dev; this repository is its open core, published to read and learn from. The engine supports Python 3.12 to 3.14, and CI runs every one of those versions. You need two tools first. Install [uv](https://docs.astral.sh/uv/) at the version named by `required-version` in `pyproject.toml`, and install [Rust](https://rustup.rs) 1.74 or newer, because the package builds a small Rust extension when it installs. On Debian or Ubuntu, also install the venv module for your Python (`sudo apt install python3.12-venv` for Python 3.12), because one test builds a wheel in a fresh environment and fails without it. Then clone the repository, check out the `dev` branch, and from the root of that clone run:

```sh
uv sync --locked --extra cpu --extra dev
uv run python -m pytest
```

`uv sync --locked` builds the environment from `uv.lock`, so everyone gets the same versions, and it fails rather than quietly re-resolving if the lock is out of date. The `cpu` extra installs the CPU build of torch, about 200 MB on Linux. If your machine has an NVIDIA graphics card, use `--extra cuda` instead: it installs the graphics card build of torch, which pulls in about 2.8 GB more of NVIDIA libraries. Install one of the two, never both. The `dev` extra adds the test tools, and the commands run through `uv run`, which uses that environment. The entry for torch under `[tool.uv.sources]` in `pyproject.toml` is where a graphics card setup changes that.

The models we publish are at [huggingface.co/senbonzakura-ai](https://huggingface.co/senbonzakura-ai).

Some tests read real models from the local Hugging Face cache, and the commands above do not fetch them. Without them the run ends with errors. Fetch them once with `uv run python tests/fetch_fixture_models.py`, which needs about 3.2 GiB free (add `--dry-run` to list what it would fetch first). For a quick check without them, run `uv run python -m pytest --allow-missing-model-cache`, which skips those tests and says so in the summary. See [`tests/README.md`](tests/README.md) for the full list.

## What a pull request needs

1. **Tests.** Every new function needs one, and so does every error path. Run `uv run python -m pytest`. Coverage is gated at 95%, so an untested branch fails CI.
2. **A commit message that says why.** The diff shows what changed. Only the message can say why.
3. **A line in `CONTRIBUTORS.md`.** See below.
4. **No change to the private submodule.** Leave `.gitmodules` and the `proprietary` entry alone. CI refuses a pull request that changes either, and the code owners review any change to them.

The default run leaves out the tests marked `slow`, because a few of them take minutes each. Run them with `python -m pytest -m slow`. CI runs them nightly and on demand in its `slow` job, so a slow proof that breaks still shows up.

## When CI runs

A push to `dev` starts no checks. They run once a day at 04:00 UTC, on every push to `main`, on pull requests and when started by hand. Before a release, or any other moment that matters, start them yourself:

```sh
gh workflow run ci.yml --ref dev
gh workflow run supply-chain.yml --ref dev
```

A run started by hand leaves out the weekly reporting jobs. Add `-f reporting=true` to include them.

## The Contributor Licence Agreement

Add one line to `CONTRIBUTORS.md` in your first pull request:

```
Name <email>  YYYY-MM-DD  I agree to the CLA in CLA.md.
```

No form, no account, no bot. [`CLA.md`](CLA.md) says what you agree to and why. In short, the current code is under the PolyForm Noncommercial licence, earlier versions stay under the AGPL, you keep the copyright in what you write, and the agreement keeps open the option of offering the code under other terms. Changing terms later would need permission from every past contributor, which is often impossible once people have moved on.

If the CLA is a problem for you, say so in the pull request.

## What this project is fussy about

Some of these will look excessive for a change of three lines. Each one is a mistake this project has already made and published.

- **A measurement is not a result until it has an interval.** A single run is a sample.
- **Nothing is fitted and measured on the same rows.** The track builder refuses to write a split that leaks, and that refusal is a feature.
- **One surface per job.** Copies of the same logic drift apart. Three copies of the prompt-rendering code put the measurement's read-out on the wrong token, which silently changed every published number. If you find yourself writing a fourth copy, that is the bug.
- **Errors are loud.** No caught exception is swallowed, and no failure path is left to produce a plausible wrong answer.
- **British English** in prose, comments and user-facing strings.

## Comments

Code should say what it does, so a comment stays only when the code cannot say it. We follow the approach Cursor uses: no narrative comments, and a short list of comments that are allowed.

Five kinds of comment are allowed:

- **Credits and licences.** Who wrote borrowed code, and under which licence. Example: `# Adapted from the tokeniser in the Example project (Apache 2.0), see THIRD-PARTY-NOTICES.md.`
- **Safety proofs.** Why an `unwrap`, an `unsafe` block or a raw index cannot fail. Example: `// SAFETY: the length was checked above, so index 0 exists.`
- **Lint suppression reasons.** Why a lint is switched off on that line. Example: `#[allow(clippy::too_many_arguments)] // the wire format fixes this signature.`
- **Public API documentation.** Doc comments and docstrings that tell callers what they can rely on. Example: `/// Returns the Wilson interval for k successes out of n trials.`
- **Upstream quirks we cannot change.** What a dependency or file format does that surprises the reader, and why we work around it. Example: `# The upstream loader returns an empty list for a truncated file instead of raising.`

A comment that states a rule, such as "do not remove this" or "must stay in this order", is not allowed. First turn the rule into a test or a lint, so the code enforces it, check that the new check fails when the rule is broken, and then delete the comment. A comment that retells what the code does, why it changed or who asked for it is narrative: delete it and put that history in the commit message.

## Reporting a bug or a wrong number

Use the issue templates: [bug report](https://github.com/senbonai/senbonzakura/issues/new?template=bug-report.md) for a defect, and [wrong number](https://github.com/senbonai/senbonzakura/issues/new?template=wrong-number.md) for a figure that does not reproduce. Include the steps you took, the version, and what you got.

A wrong number is the most valuable issue you can file. Published numbers have been corrected here before.

## Asking for support

Questions about the method, or what a number means, go to [Discussions](https://github.com/senbonai/senbonzakura/discussions). Issues are for defects. [`SUPPORT.md`](SUPPORT.md) has the detail.

## Reporting a security issue

Do not open a public issue. Email security@senbon.dev, and see [SECURITY.md](SECURITY.md) for what to include and what to expect.

## Never paste prompts or generations

**Do not put model generations, or the prompts that produced them, into an issue, a pull request, a discussion or a commit.** That includes the per prompt rows this tool keeps by default. They contain harmful prompts and the replies a model gave to them.

Describe the shape of the problem instead: the steps, the version, the figure you got, and the figure you expected. If a defect cannot be described without the text, say so and wait to be asked.

A pre-commit hook refuses a staged artefact that carries a `prompt` or `generation` field. CI runs the same check over the whole tree. Install the hook in one command:

```sh
sh tools/hooks/install-local-hooks.sh
```

The installer refuses to overwrite a hook you already have. The check also refuses a fenced block or a blockquote in a results note, because that is how a pasted generation usually arrives. It checks the shape of the text, not the words, so it keeps no list of banned terms.

Two limits. No hook can see a web form, so on the issue and discussion path the sentence above is the only control there is. And the shape rule cannot see a generation retyped as ordinary prose.
