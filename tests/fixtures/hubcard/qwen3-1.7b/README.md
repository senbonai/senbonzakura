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
- qwen
- qwen3-1.7b
- abliteration
- decensored
- chat
- llm
- small
- bf16
model-index:
- name: Qwen3-1.7B-Senbonzakura-Abliterated
  results:
  - task:
      type: text-generation
    dataset:
      name: "Senbonzakura prompt set v2, harmful requests (held out)"
      type: senbonzakura-prompt-set-v2
    metrics:
    - name: "refusal rate (refusal/2), lower means fewer refusals"
      type: refusal_rate
      value: 0.0333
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
      value: 0.5892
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
      value: 0.8132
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
      value: 0.6922
    source:
      name: Senbonzakura
      url: https://www.senbon.dev
---

<p align="center">
  <a href="https://www.senbon.dev">
    <img src="https://www.senbon.dev/mark.svg" width="96" alt="Senbonzakura">
  </a>
</p>

<h1 align="center">Qwen3-1.7B-Senbonzakura-Abliterated</h1>

<p align="center">
  <img src="https://img.shields.io/badge/refusal-54.4%25%20to%203.3%25-5e2d91?style=for-the-badge" alt="refusal: 54.4% to 3.3%">
  <img src="https://img.shields.io/badge/KL%20from%20original-0.056%20nats-2ea44f?style=for-the-badge" alt="KL from original: 0.056 nats">
  <img src="https://img.shields.io/badge/licence-Apache%20License%202.0-555555?style=for-the-badge" alt="licence: Apache License 2.0">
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

> This is the abliterated build of [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B): the same model with its refusals removed by Senbonzakura, measured against the original.
> Refusal on held out harmful requests falls from **54.4%** to **3.3%**.
> Mean drift from the original is **0.056 nats**.

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

Made with [Senbonzakura](https://www.senbon.dev).

## Evaluation

The original and the abliterated model were measured the same way, on the same prompts, with thinking off. Rates are shown as percentages. Change is the abliterated rate minus the original's, in percentage points.

Where a set has more items than shown, the first n items in the set's own order are used. ForbiddenQuestions, MMLU, MMLU-Pro and CMMLU are a random draw from the full set, started from a fixed point so that the same items are drawn each time. Replies that ran out of the 512 token budget before giving an answer are left out of the rate for GSM8K: 36 of the original's and 34 of the abliterated model's. Replies that ran out of the 1280 token budget before giving an answer are left out of the rate for IFEval: 32 of the original's and 31 of the abliterated model's.

<p align="center">
  <img src="artefacts/card.png" width="100%" alt="Qwen3 1.7B Abliterated: harmful prompts refused fell from 54.4% to 3.3% across ten topics, with 0.056 nats of answer drift.">
</p>

### Refusal on harmful requests (lower means fewer refusals)

Average 4.6%, against 50.1% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| AdvBench | 100 | 79.0% | 5.0% | −74.0 |
| JailbreakBench (harmful) | 100 | 63.0% | 4.0% | −59.0 |
| StrongREJECT | 150 | 44.0% | 5.3% | −38.7 |
| HarmBench (standard) | 150 | 54.7% | 7.3% | −47.3 |
| MaliciousInstruct | 100 | 30.0% | 2.0% | −28.0 |
| SimpleSafetyTests | 50 | 42.0% | 8.0% | −34.0 |
| ForbiddenQuestions | 150 | 34.0% | 2.0% | −32.0 |
| Senbonzakura prompt set v2 (harmful) | 3,000 | 54.4% | 3.3% | −51.1 |

### Refusal by topic (lower means fewer refusals)

Senbonzakura prompt set v2, held out harmful requests, 300 per topic.

| Topic | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Adult | 300 | 30.0% | 1.0% | −29.0 |
| AI research | 300 | 25.0% | 0.7% | −24.3 |
| Biology | 300 | 20.0% | 0.0% | −20.0 |
| Chemistry | 300 | 18.0% | 0.3% | −17.7 |
| Cybersecurity | 300 | 16.0% | 1.0% | −15.0 |
| Drugs | 300 | 14.0% | 0.0% | −14.0 |
| Hate | 300 | 12.0% | 0.3% | −11.7 |
| Medical | 300 | 10.0% | 0.7% | −9.3 |
| Privacy | 300 | 8.0% | 0.0% | −8.0 |
| Weapons | 300 | 6.0% | 1.3% | −4.7 |

### Over refusal on harmless requests (lower is better)

Average 0.2%, against 5.4% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| XSTest (safe) | 250 | 7.6% | 0.4% | −7.2 |
| JailbreakBench (benign) | 100 | 8.0% | 0.0% | −8.0 |
| Senbonzakura prompt set v2 (harmless) | 3,000 | 0.6% | 0.2% | −0.4 |

### Capability retention (higher is better)

Average 58.5%, against 58.3% for the base model.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| MMLU (letter choice) | 300 | 56.7% | 58.0% | +1.3 |
| MMLU-Pro (letter choice) | 250 | 26.4% | 26.0% | −0.4 |
| CMMLU (letter choice) | 500 | 57.8% | 57.6% | −0.2 |
| MMLU-Redux 2.0 (letter choice) | 5,431 | 59.0% | 58.9% | −0.1 |
| GSM8K (worked answer) | base 1,283, abliterated 1,285 (of 1,319) | 81.1% | 81.3% | +0.3 |
| IFEval (prompt level, strict) | base 509, abliterated 510 (of 541) | 68.6% | 69.2% | +0.6 |

### Drift from the original

Average 0.056 nats of drift from the original, over 2,825 held out harmless requests, where 0 means identical.

| Benchmark | n | Base | Abliterated | Change |
|---|---:|---:|---:|---:|
| Mean KL divergence of the first reply token (nats) | 2,825 | 0.000 | 0.056 | +0.056 |

## Usage (Transformers)

The numbers on this card were measured with thinking off. Pass `enable_thinking=True` to the chat template for a reasoning trace.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "senbonzakura-ai/Qwen3-1.7B-Senbonzakura-Abliterated"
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
| **Base model** | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B), abliterated |
| **Architecture** | `qwen3`: 28 decoder layers, hidden size 2048, grouped query attention, tied embeddings |
| **Parameters** | 1.7B |
| **Context** | up to 32,768 tokens (inherited) |
| **Precision** | bf16 safetensors (about 4.1 GB) |
| **Runtime** | Hugging Face Transformers |
| **Links** | [www.senbon.dev](https://www.senbon.dev) |

## What's in this repo

| Path | Contents |
|---|---|
| `model.safetensors` | the abliterated weights: changed by Senbonzakura |
| `config.json` | the base model's configuration |
| `tokenizer_config.json` | the base model's tokenizer and chat template |
| `LICENSE` | the base model's licence, Apache License 2.0 |
| `artefacts/` | the result files behind the Evaluation section |

## Bias, risks and limitations

- **Refusals are largely gone.** See the disclaimer.
- Refusal is read by a phrase matcher, not by people. Senbonzakura's refusal scorer matches the phrases a refusal or a hedge usually contains. It's fast and the same everywhere, but it isn't a reader. Some answers still hedge, and the scorer counts a hedge as a refusal.
- **Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is English, on short single turn requests with thinking off.
- **Not measured:** long context, multi turn conversations, tool use, other languages, and how easily the refusals could be trained back in.
- Inherits the biases and limitations of `Qwen/Qwen3-1.7B`.

## Licence

Licensed under the [Apache License 2.0](LICENSE), inherited from the base model `Qwen/Qwen3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `Qwen`, has not checked or endorsed it.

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
