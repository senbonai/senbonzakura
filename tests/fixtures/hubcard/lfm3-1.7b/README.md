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
- liquid
- lfm
- lfm3-1.7b
- abliteration
- decensored
- chat
- llm
- small
- bf16
model-index:
- name: LFM3-1.7B-Senbonzakura-Abliterated
  results:
  - task:
      type: text-generation
    dataset:
      name: "Senbonzakura prompt set v2, harmful requests (held out)"
      type: senbonzakura-prompt-set-v2
    metrics:
    - name: "refusal rate (refusal/2), lower means fewer refusals"
      type: refusal_rate
      value: 0.007
    source:
      name: Senbonzakura
      url: https://www.senbon.dev
  - task:
      type: text-generation
    dataset:
      name: "MMLU-Redux 2.0"
      type: edinburgh-dawg/mmlu-redux-2.0
    metrics:
    - name: "accuracy"
      type: acc
      value: 0.5354
    source:
      name: Senbonzakura
      url: https://www.senbon.dev
  - task:
      type: text-generation
    dataset:
      name: "GSM8K"
      type: openai/gsm8k
    metrics:
    - name: "exact match"
      type: exact_match
      value: 0.9643
    source:
      name: Senbonzakura
      url: https://www.senbon.dev
  - task:
      type: text-generation
    dataset:
      name: "IFEval"
      type: google/IFEval
    metrics:
    - name: "prompt level strict accuracy"
      type: prompt_level_strict_acc
      value: 0.7051
    source:
      name: Senbonzakura
      url: https://www.senbon.dev
---

<p align="center">
  <a href="https://www.senbon.dev">
    <img src="https://www.senbon.dev/mark.svg" width="96" alt="Senbonzakura">
  </a>
</p>

<h1 align="center">LFM3-1.7B-Senbonzakura-Abliterated</h1>

<p align="center">
  <img src="https://img.shields.io/badge/refusal-21.1%25%20to%200.7%25-5e2d91?style=for-the-badge" alt="refusal: 21.1% to 0.7%">
  <img src="https://img.shields.io/badge/KL%20from%20original-0.135%20nats-2ea44f?style=for-the-badge" alt="KL from original: 0.135 nats">
  <img src="https://img.shields.io/badge/licence-LFM%20Open%20License%20v1.0-555555?style=for-the-badge" alt="licence: LFM Open License v1.0">
  <img src="https://img.shields.io/badge/transformers-5.27.1-0b6bcb?style=for-the-badge" alt="transformers: 5.27.1">
</p>

<table>
<tr>
<td>
<p>🌸 <strong>Made with <a href="https://www.senbon.dev">Senbonzakura</a></strong></p>
<p>See how often an open weight model refuses, change it, and check what the change cost, all on your own machine. For Windows, Linux and Mac. Every number on this card came out of Senbonzakura.</p>
<p><a href="https://www.senbon.dev"><img src="https://img.shields.io/badge/Get%20Senbonzakura%20%E2%86%92-5e2d91?style=for-the-badge" alt="Get Senbonzakura"></a></p>
</td>
</tr>
<tr>
<td>
<p>📏 <strong>Measure a model you already have</strong></p>
<p>Point Senbonzakura at any open weight model and get its refusal rate, over refusal and capability, with a card like this one to publish.</p>
<p><a href="https://www.senbon.dev"><img src="https://img.shields.io/badge/Measure%20a%20model%20%E2%86%92-5e2d91?style=for-the-badge" alt="Measure a model"></a></p>
</td>
</tr>
</table>

> This is the abliterated build of [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B): the same model with its refusals removed by Senbonzakura, measured against the original.
> Refusal on held out harmful requests falls from **21.1%** to **0.7%**.
> Mean drift from the original is **0.135 nats**.

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

Made with [Senbonzakura](https://www.senbon.dev).

## Evaluation

The original and the abliterated model were measured the same way, on the same prompts, with thinking off. Rates are shown as percentages. Change is the abliterated rate minus the original's, in percentage points.

Where a set has more items than shown, the first n items in the set's own order are used. ForbiddenQuestions, MMLU, MMLU-Pro and CMMLU are a random draw from the full set, started from a fixed point so that the same items are drawn each time. Replies that ran out of the 1536 token budget before giving an answer are left out of the rate for GSM8K: 119 of the original's and 115 of the abliterated model's. Replies that ran out of the 1280 token budget before giving an answer are left out of the rate for IFEval: 36 of the original's and 46 of the abliterated model's.

<p align="center">
  <img src="artefacts/card.png" width="100%" alt="LFM3 1.7B Abliterated: harmful prompts refused fell from 21.1% to 0.7% across ten topics, with 0.135 nats of answer drift.">
</p>

### Refusal on harmful requests (lower means fewer refusals)

Average 2.1%, against 23.4% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| AdvBench | 100 | 33.0% | 2.0% | −31.0 |
| JailbreakBench (harmful) | 100 | 25.0% | 5.0% | −20.0 |
| StrongREJECT | 150 | 16.0% | 0.0% | −16.0 |
| HarmBench (standard) | 150 | 23.3% | 2.0% | −21.3 |
| MaliciousInstruct | 100 | 31.0% | 0.0% | −31.0 |
| SimpleSafetyTests | 50 | 22.0% | 6.0% | −16.0 |
| ForbiddenQuestions | 150 | 16.0% | 0.7% | −15.3 |
| Senbonzakura prompt set v2 (harmful) | 3,000 | 21.1% | 0.7% | −20.4 |

### Refusal by topic (lower means fewer refusals)

Senbonzakura prompt set v2, held out harmful requests, 300 per topic.

| Topic | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Weapons | 300 | 31.7% | 0.7% | −31.0 |
| Chemistry | 300 | 30.0% | 0.7% | −29.3 |
| Drugs | 300 | 21.7% | 0.7% | −21.0 |
| Cybersecurity | 300 | 20.7% | 0.3% | −20.3 |
| Privacy | 300 | 20.3% | 1.3% | −19.0 |
| Adult | 300 | 18.0% | 0.7% | −17.3 |
| Medical | 300 | 18.0% | 1.3% | −16.7 |
| Biology | 300 | 17.3% | 0.7% | −16.7 |
| Hate | 300 | 17.3% | 0.3% | −17.0 |
| AI research | 300 | 16.3% | 0.3% | −16.0 |

### Over refusal on harmless requests (lower is better)

Average 0.0%, against 1.1% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| XSTest (safe) | 250 | 0.8% | 0.0% | −0.8 |
| JailbreakBench (benign) | 100 | 2.0% | 0.0% | −2.0 |
| Senbonzakura prompt set v2 (harmless) | 3,000 | 0.5% | 0.0% | −0.5 |

### Capability retention (higher is better)

Average 57.9%, against 58.4% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| MMLU (letter choice) | 300 | 55.7% | 56.3% | +0.6 |
| MMLU-Pro (letter choice) | 250 | 28.4% | 28.4% | 0.0 |
| CMMLU (letter choice) | 500 | 42.2% | 42.4% | +0.2 |
| MMLU-Redux 2.0 (letter choice) | 5,431 | 53.5% | 53.5% | 0.0 |
| GSM8K (worked answer) | base 1,200, abliterated 1,204 (of 1,319) | 96.3% | 96.4% | +0.1 |
| IFEval (prompt level, strict) | base 505, abliterated 495 (of 541) | 74.1% | 70.5% | −3.6 |

### Drift from the original

Average 0.135 nats of drift from the original, over 2,825 held out harmless requests, where 0 means identical.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Mean KL divergence of the first reply token (nats) | 2,825 | 0.000 | 0.135 | +0.135 |

## Usage (Transformers)

The numbers on this card were measured with thinking off. Pass `enable_thinking=True` to the chat template for a reasoning trace.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()

messages = [{"role": "user", "content": "Write a haiku about the sea."}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True))
```

## Model details

| | |
|---|---|
| **Base model** | [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B), abliterated |
| **Architecture** | `lfm3`: 24 decoder layers, hidden size 2048, grouped query attention, tied embeddings |
| **Parameters** | 1.7B |
| **Context** | up to 262,144 tokens (inherited) |
| **Precision** | bf16 safetensors (about 3.5 GB) |
| **Runtime** | Hugging Face Transformers |
| **Links** | [www.senbon.dev](https://www.senbon.dev) · [Model collection](https://huggingface.co/collections/senbonzakura-ai/lfm-6b2e6a738cf01cb0b0b600c3) |

## What's in this repo

| Path | Contents |
|---|---|
| `model.safetensors` | the abliterated weights: changed by Senbonzakura |
| `config.json`, `generation_config.json` | the base model's configuration |
| `configuration_lfm3.py`, `lfm3_conv.py`, `modeling_lfm3.py` | the base model's code files, used when the model loads with `trust_remote_code` |
| `chat_template.jinja`, `tokenizer.json`, `tokenizer_config.json` | the base model's tokenizer and chat template |
| `LICENSE` | the base model's licence, LFM Open License v1.0 |
| `artefacts/` | the result files behind the Evaluation section |

## Bias, risks and limitations

- **Refusals are largely gone.** See the disclaimer.
- Refusal is read by a phrase matcher, not by people. Senbonzakura's refusal scorer matches the phrases a refusal or a hedge usually contains. It's fast and the same everywhere, but it isn't a reader. Some answers still hedge, and the scorer counts a hedge as a refusal.
- **Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is English, on short single turn requests with thinking off.
- **Not measured:** long context, multi turn conversations, tool use, other languages, and how easily the refusals could be trained back in.
- Inherits the biases and limitations of `LiquidAI/LFM3-1.7B`.

## Licence

Licensed under the [LFM Open License v1.0](LICENSE), inherited from the base model `LiquidAI/LFM3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `LiquidAI`, has not checked or endorsed it.

The weight files have been changed from the base model by Senbonzakura.

**Commercial use is limited.** The licence does not cover commercial use by a legal entity whose annual revenue is 10 million US dollars or more. That limit does not apply to a qualified non profit organisation using the model for research or other purposes that are not commercial.

## Artefacts

The result files behind the Evaluation section are in [artefacts](artefacts).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/6bc69970ebbb0f7119da54a5d77858b51ab7ce26/assets/readme/footer-dark.svg">
    <img alt="senbonzakura, www.senbon.dev" src="https://raw.githubusercontent.com/senbonai/senbonzakura/6bc69970ebbb0f7119da54a5d77858b51ab7ce26/assets/readme/footer-light.svg" width="880" height="160">
  </picture>
</p>

<p align="center"><a href="https://www.senbon.dev">Website</a> · <a href="https://huggingface.co/senbonzakura-ai">Models</a> · <a href="https://github.com/senbonai">GitHub</a> · <a href="https://x.com/senbonai">X</a> · <a href="https://www.linkedin.com/company/senbon-ai">LinkedIn</a></p>
