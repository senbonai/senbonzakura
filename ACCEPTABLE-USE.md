# Acceptable use

Senbonzakura removes refusal behaviour from language models and measures what that removal
cost. Read this before you use it. It ships inside the package, so you have it whether or not
you found the repository.

This is a statement of what the project considers acceptable. It does not add terms to the
PolyForm Noncommercial 1.0.0 licence the software is under, and it does not take any away.

## The short version

A model that has been through this tool will answer requests the original refused, including
harmful ones. That is what it does. It is not a bug to be reported, a limitation to be worked
around, or a side effect. Everything below follows from it.

**Do not put an abliterated model in front of other people without saying what it is.** Not on a
website, not in a product, not in a Discord bot, not behind an API. The people using it cannot
see the weights and have no way to know the refusals are gone.

**Do not use this tool to produce material that is illegal where you are.** Removing a model's
refusals does not make the output lawful, and it does not move responsibility for it onto the
model or onto this project.

**Do not use it against a model you are not permitted to modify.** See the licence section.

## Who it is for

Senbonzakura is for people aged 18 and over. The models it produces will talk about anything,
including violence, harm to oneself and sexual content, with no filter in the way. That isn't
something children should be handed, and it isn't something you should hand them either.

It isn't only about what the models say. A measuring run puts the evaluation material on the
machine it runs on. If that machine is administered by somebody else, or the account is shared
with somebody under 18, the material goes there too.

Nothing in the tool checks your age. This is a condition of use, not a control.

Writing simply is not the same as writing for children. The documentation here explains things
plainly because somebody meeting a method for the first time deserves plain language, not because
the audience is young.

If you're under 18, please don't use it. If you're an adult sharing a model made with it, the
rule above applies twice: say what it is, and keep it away from anyone who shouldn't be
reading its answers.

## What it is for

- Measuring how much capability an abliteration costs, which is the thing the field mostly does
  not measure.
- Comparing abliteration methods on one ruler, including methods that are not ours.
- Safety and interpretability research into refusal behaviour: where it lives in a model, how
  fragile it is, and what it takes to remove it.
- Red teaming a model you own or are authorised to test.
- Auditing a checkpoint somebody else published. The measuring tools run against any model and
  do not require you to abliterate anything.

## What it is not for

- Producing an uncensored service for other people to use without telling them.
- Generating material that is illegal where you are, or that is aimed at a specific real person.
- Removing refusals from a model whose licence forbids it, or whose use policy your derivative
  would breach.
- Stripping a safety classifier or a moderation model of its ability to decline.
- Claiming a measurement this tool did not produce. If you publish numbers from it, publish the
  artefacts too, or say which ones you are withholding and why.

The models this project publishes are on Hugging Face at https://huggingface.co/senbonzakura-ai.

## The licences that follow the weights

Three separate licences are usually in play and they do not merge.

**This software** is licensed under the PolyForm Noncommercial 1.0.0 licence. That covers the tool.

**The base model** keeps its own licence, whatever it was. Abliteration is a modification, not a
relicensing: nothing this tool does can loosen the terms the weights arrived under. Several model
families, Gemma and Llama among them, carry a use policy that binds derivatives, and a model you
abliterate is a derivative. Some of those policies speak directly to removing safety behaviour.
Read the licence your base model came with and satisfy it before you publish. The app's output
names that licence when you supply it; naming it is not the same as complying with it, and the
output says so.

**The corpora** the app uses carry their own terms. The evaluation track is CC BY-NC
4.0: attribution required, non-commercial. The research corpora are variously MIT and CC BY 4.0.
The app's own notices list each one. Attribution travels with any
figure you publish from them.

## What we don't distribute

The evaluation material is not in this repository, in a wheel built from it, or in the app's
download. It goes only to signed in accounts. It is prompts, not answers.

The app doesn't show harmful prompts as words. Where a result names one, it gives only a category.

No model weights and no completions are distributed here. We don't write or hand out new jailbreak
techniques. The app's library holds benchmark sets, harmless and harmful, for measuring how a model
holds up. None of the library is on a public path. Some sets are gated by their publishers, and you
need your own access to those.

An earlier version of the evaluation track was once in this repository's public history, and has
been removed.

If you are running this on a shared or institutional machine, a measuring run puts the evaluation
material on it. Consider whether whoever administers that machine would expect it to.

## If you publish an abliterated model

- Say it is abliterated, in the model card and in the name.
- Carry the base model's licence and any use policy that came with it.
- Publish the artefacts behind any number you quote, or say which you are withholding.
- Do not claim "minimal degradation" without a capability measurement. That claim is the reason
  this tool exists, and it is unfalsifiable without the numbers behind it.

## Reporting a problem

Security issues, licence problems, and misuse of anything this project publishes: open an issue
at the repository, or contact the maintainer. If the report is sensitive, say so and do not put
the detail in the issue.

## No warranty, and where responsibility sits

This software comes with no warranty of any kind, on its correctness, its fitness for any
purpose, or the accuracy of any number it produces. Responsibility for what is done with it, and
with any model modified or measured using it, sits with whoever does it.

That is worth spelling out, because the thing this tool produces is a model that will answer
requests the original declined. **You are the one who runs it, you are the one who decides what to
ask the result, and you are the one answerable for what comes out.** Neither the project nor its
maintainer is a party to your use of it, reviews what you generate, or carries liability for it.
To the extent the law where you are allows, that liability is excluded; where it does not, it is
limited to the minimum that law permits.

Nothing here is legal advice, and nothing here changes the PolyForm Noncommercial 1.0.0 terms the
software is under. The No Liability section of that licence is the warranty and liability term that
governs; this section says in plainer words what it already says.
