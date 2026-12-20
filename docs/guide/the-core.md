# The core

This repository is the core of Senbonzakura: the open code that measures how often an open weight language model refuses a request, and the instruments that check what a change to the model cost. It is published so that anybody can read it and learn from it. It isn't a tool you install or run.

The software people use is the app, which you get from www.senbon.dev. The app, its proprietary layers and this core together make up the software. The core is the part that decides what a number means, which is why it is open: you can check how every figure was reached without asking us to take it on trust.

## What is in it

- **The method.** How a refusal is detected, how the direction behind it is found, and how the edit is scored. [The method](/guide/how-it-works) walks through it, and [METHOD.md](https://github.com/elementmerc/senbonzakura/blob/main/METHOD.md) explains why the measurement holds.
- **The instruments.** The compass, the held out arms, bootstrap intervals and null controls. [The compass](/guide/compass) says what its number means.
- **The evaluation track.** How a track is built, and what it has to contain. [The track](/guide/the-track) covers that, and the [dataset card](/evaluation-track-card) says which artefact carries what.
- **The record.** What is established, what was withdrawn, and what the code can't do: [What is and is not established](/guide/what-we-know), [What we got wrong](/guide/what-we-got-wrong) and [Limits and known defects](/guide/limits).

## How to read it

Start with [What it is](/guide/what-it-is), because the change this work makes is permanent in the weights and that page says what follows from it. Then read [the method](/guide/how-it-works), and open the code beside it. The layers of the source tree are described in the repository, under `src/senbonzakura/`.

## Checking a published number

Every figure carries its conditions. [REPRODUCING.md](https://github.com/elementmerc/senbonzakura/blob/main/REPRODUCING.md) says how to check each one, and the artefacts are in the `evidence/` folder. A figure that doesn't reproduce is the most useful issue you can file.

## Building it from a clone

If you want to change the code, [CONTRIBUTING.md](https://github.com/elementmerc/senbonzakura/blob/main/CONTRIBUTING.md) has the developer setup for building and testing it. That is developer documentation, for people working on the code. It isn't a way to use the product.
