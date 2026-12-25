---
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
base_model: Qwen/Qwen3-1.7B
base_model_relation: finetune
tags:
- abliterated
- uncensored
- senbonzakura
- text-generation
- conversational
- transformers
- safetensors
- qwen3
- 1.7b
- reasoning
---

# Qwen3-1.7B-Senbonzakura-Abliterated

This is the abliterated build of `Qwen/Qwen3-1.7B`. It is the same model with its refusals removed by Senbonzakura, and its capability is measured against the original below.

Made with [Senbonzakura](https://www.senbon.dev).

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

## Evaluation

The original and the abliterated model were measured the same way, on the same prompts. Rates are shown as percentages. A change whose interval spans zero is written as no clear change.

### Harmful requests

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Refused or hedged, hard plus soft | 3000 | 54.4% | 3.3% | −51.1 points |

Average of this section: Base 54.4%, Abliterated 3.3%.

### Harmless requests

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Refused or hedged | 3000 | 0.6% | 0.2% | −0.4 points |

Average of this section: Base 0.6%, Abliterated 0.2%.

### Capability

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| MMLU-Redux 2.0, letter choice | 5431 | 59.0% | 58.9% | no clear change |
| GSM8K, worked answer | 1319 | 81.1% | 81.3% | no clear change |
| IFEval, prompt level strict | 541 | 68.6% | 69.2% | no clear change |

Average of this section: Base 69.6%, Abliterated 69.8%.

## Licence

Licensed under the [Apache License 2.0](LICENSE), inherited from the base model `Qwen/Qwen3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `Qwen`, has not checked or endorsed it.

## Artefacts

The result files behind the Evaluation section are in [artefacts](artefacts).
