# senbonzakura-check

Reads an evaluation result file and reports how the number could be wrong.

**It starts in seconds and pulls nothing.** No torch, no model, no corpus, no GPU, no network.
It reads JSON and does arithmetic.

It understands result files from
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness),
[Inspect](https://inspect.aisi.org.uk), and
[senbonzakura](https://github.com/elementmerc/senbonzakura) itself, at the **artefact** level:
it never imports those tools, so their release schedule is not your breakage.

Every finding names four things, because a finding that says only what fired sends you to the
source:

- what it detects
- **the incident that motivated it**, because a finding with no citation is an opinion
- how to fix it
- **what would make the check wrong**, so you can judge it without reading the code

A file the checker cannot parse is reported **unchecked**, never clean. A clean report on
something nobody read is indistinguishable from a clean bill of health, so the report says how
many checks **did not apply** to each file. "Nothing found" across checks that could not run is a
different statement from "nothing found".

**A clean report is not a certificate.** It looks for known failure modes. It cannot tell you a
number is right, and it says so in its own output.

## Adding a check

A check is a JSON file in `checks/`, and the engine never hardcodes one. It carries an id, what
it detects, the incident behind it, the remedy, a confidence, what would make it wrong, and two
controls: a document that makes it fire and one that does not. **A check that cannot demonstrate
firing is not merged**, because a check nobody has watched fail is a check nobody has tested.

## Licence

PolyForm Noncommercial 1.0.0. This is part of
[senbonzakura](https://github.com/elementmerc/senbonzakura); the abliterator lives in the
`senbonzakura` distribution and brings the deep-learning stack with it. This one does not.
