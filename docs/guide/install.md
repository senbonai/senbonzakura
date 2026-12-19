# Install

Build the engine from a clone of the repository. The checker installs first, because the engine depends on `senbonzakura-check` by name:

```sh
git clone --branch dev https://github.com/senbonai/senbonzakura
cd senbonzakura
pip install ./checker
pip install .
python -m senbonzakura setup
```

The checker is torch-free and installs in seconds. If all you want is to check somebody else's result file, `pip install ./checker` from the clone is the whole install. Their dependencies, such as torch, still come from the package index.

**The track is not in the clone.** A source checkout carries no packed evaluation track, so `--track default` needs it built first with `tools/packaging/pack_track.py`. The track holds roughly 6,200 harmful prompts on your disk.

**The quantiser needs its binaries.** A clone carries no llama.cpp binaries, so `convert` and `quantise` work only where those binaries are present. `python -m senbonzakura doctor` says whether they are.

If you want to read how the measurements work, the [method](/guide/how-it-works) and the [limits](/guide/limits) pages say what the numbers mean. They do not depend on installing anything.
