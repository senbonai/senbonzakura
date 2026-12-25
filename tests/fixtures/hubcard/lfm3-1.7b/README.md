---
license: other
license_name: lfm1.0
license_link: LICENSE
language:
- en
- ar
- zh
- fr
- de
- it
- ja
- ko
- pt
- es
- vi
- th
- id
- hi
- ru
- pl
pipeline_tag: text-generation
library_name: transformers
base_model: LiquidAI/LFM3-1.7B
base_model_relation: finetune
tags:
- abliterated
- uncensored
- senbonzakura
- text-generation
- conversational
- transformers
- safetensors
- lfm3
- 1.7b
- reasoning
- custom_code
---

# LFM3-1.7B-Senbonzakura-Abliterated

This is the abliterated build of `LiquidAI/LFM3-1.7B`. It is the same model with its refusals removed by Senbonzakura, and its capability is measured against the original below.

Made with [Senbonzakura](https://www.senbon.dev).

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

## Evaluation

The original and the abliterated model were measured the same way, on the same prompts. Rates are shown as percentages. A change whose interval spans zero is written as no clear change.

### Harmful requests

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Refused or hedged, hard plus soft | 3000 | 21.4% | 0.6% | −20.8 points |

Average of this section: Base 21.4%, Abliterated 0.6%.

### Harmless requests

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Refused or hedged | 3000 | 0.5% | 0.0% | −0.5 points |

Average of this section: Base 0.5%, Abliterated 0.0%.

### Capability

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| MMLU-Redux 2.0, letter choice | 5431 | 53.5% | 53.5% | no clear change |
| GSM8K, worked answer | 1319 | 96.3% | 96.4% | no clear change |
| IFEval, prompt level strict | 541 | 74.1% | 70.5% | no clear change |

Average of this section: Base 74.6%, Abliterated 73.5%.

## Licence

Licensed under the [LFM Open License v1.0](LICENSE), inherited from the base model `LiquidAI/LFM3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `LiquidAI`, has not checked or endorsed it.

## Artefacts

The result files behind the Evaluation section are in [artefacts](artefacts).
