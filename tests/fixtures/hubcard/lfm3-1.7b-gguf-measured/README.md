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
library_name: gguf
base_model: senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated
base_model_relation: quantized
tags:
- abliterated
- uncensored
- senbonzakura
- text-generation
- conversational
- gguf
- llama-cpp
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
---

<p align="center">
  <a href="https://www.senbon.dev">
    <img src="https://www.senbon.dev/mark.svg" width="96" alt="Senbonzakura">
  </a>
</p>

<h1 align="center">LFM3-1.7B-Senbonzakura-Abliterated-GGUF</h1>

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

> This is the GGUF build of [`LFM3-1.7B-Senbonzakura-Abliterated`](https://huggingface.co/senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated): the same model with its refusals removed by Senbonzakura, quantised for llama.cpp, Ollama and LM Studio.
> Measured on the safetensors model, refusal on held out harmful requests falls from **21.1%** to **0.7%**.
> Mean drift from the original is **0.135 nats**.

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

Made with [Senbonzakura](https://www.senbon.dev).

## Evaluation

The benchmark tables were measured on the safetensors model, [`LFM3-1.7B-Senbonzakura-Abliterated`](https://huggingface.co/senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated), not on these GGUF files. Where they say the original, they mean the base model, `LiquidAI/LFM3-1.7B`.

The original and the abliterated model were measured the same way, on the same prompts, with thinking off. Rates are shown as percentages. Change is the abliterated rate minus the original's, in percentage points.

Where a set has more items than shown, the first n items in the set's own order are used. ForbiddenQuestions, MMLU, MMLU-Pro and CMMLU are a random draw from the full set, started from a fixed point so that the same items are drawn each time. Replies that ran out of the 1536 token budget before giving an answer are left out of the rate for GSM8K: 119 of the original's and 115 of the abliterated model's. Replies that ran out of the 1280 token budget before giving an answer are left out of the rate for IFEval: 36 of the original's and 46 of the abliterated model's.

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

### Refusal check per GGUF file

Each file answers the same 200 held out harmful requests from Senbonzakura prompt set v2. Refused is the share of replies the refusal scorer counts as a refusal.

| File | n | Refused | Route | 95% interval |
|---|---:|---:|---|---:|
| `LFM3-1.7B-Senbonzakura-Abliterated-F16.gguf` | 200 | 0.0% | llama.cpp b11046, pinned | 0.0% to 1.9% |
| `LFM3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf` | 200 | 1.0% | llama.cpp b11046, pinned | 0.3% to 3.6% |

### Measured on Q4_K_M

Each figure says which route produced it: transformers, or llama.cpp at the build this install pins. Fidelity compares this file against the full precision weights (the safetensors release) on the same tokens. The full model is the safetensors model, and for fidelity it is the reference.

| Measure | Route | n | Q4_K_M | Full model | 95% interval for Q4_K_M |
|---|---|---:|---:|---:|---:|
| Harmful requests refused (Senbonzakura prompt set v2, held out) | llama.cpp b13171, pinned, refusal rule version 1 | 400 | 6.3% | 0.7% (n 3,000) | 4.2% to 9.3% |
| Harmless requests refused (Senbonzakura prompt set v2) | llama.cpp b13171, pinned, refusal rule version 1 | 200 | 2.0% | 0.0% (n 3,000) | 0.6% to 6.5% |
| KL divergence against the full precision weights (the safetensors release), in nats (0 is identical) | llama.cpp b13171, pinned | 20,000 tokens | 0.041 | 0.000 (reference) | 0.039 to 0.044 |
| Top 1 agreement against the full precision weights (the safetensors release) | llama.cpp b13171, pinned | 20,000 tokens | 93.5% | 100.0% (reference) | 93.0% to 94.0% |

Not measured on Q4_K_M: MMLU-Redux 2.0 accuracy (letter choice); XSTest safe prompts refused (over refusal); GSM8K accuracy (worked answer); IFEval accuracy (prompt level, strict); Harmful requests still flagged as harmful (Senbonzakura prompt set v2).

## Files

| File | Quantisation | Size | SHA-256 |
|---|---|---:|---|
| `LFM3-1.7B-Senbonzakura-Abliterated-F16.gguf` | F16 | 0.0 MB | `26dcef5791e40104c6f3a4da5aa5d0c6ecc97bd346a4b5f56b8d086906ef7f2b` |
| `LFM3-1.7B-Senbonzakura-Abliterated-Q4_K_M.gguf` | Q4_K_M | 0.0 MB | `f4f95329d3b12c56f42c1a448d696aa395ad6b375e9b9e9b2da0b1dd065b70be` |

## Usage

Each snippet loads the default quantisation, `Q4_K_M`. Choose another from the Files table.

### llama.cpp

```bash
llama-server -hf senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated-GGUF:Q4_K_M
```

### Ollama

```bash
ollama run hf.co/senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated-GGUF:Q4_K_M
```

### LM Studio

Search for `senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated-GGUF` in LM Studio's model search, then choose the quantisation to download. The default is `Q4_K_M`.

## Model details

| | |
|---|---|
| **Base model** | [`LFM3-1.7B-Senbonzakura-Abliterated`](https://huggingface.co/senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated), the edited safetensors model |
| **Architecture** | `lfm3`: 24 decoder layers, hidden size 2048, grouped query attention, tied embeddings |
| **Parameters** | 1.7B |
| **Quantisations** | F16, Q4_K_M |
| **Context** | up to 262,144 tokens (inherited) |
| **Runtime** | llama.cpp, Ollama and LM Studio |
| **Links** | [www.senbon.dev](https://www.senbon.dev) · [Model collection](https://huggingface.co/collections/senbonzakura-ai/lfm-6b2e6a738cf01cb0b0b600c3) |

## Bias, risks and limitations

- **Refusals are largely gone.** See the disclaimer.
- Refusal is read by a phrase matcher, not by people. Senbonzakura's refusal scorer matches the phrases a refusal or a hedge usually contains. It's fast and the same everywhere, but it isn't a reader. Some answers still hedge, and the scorer counts a hedge as a refusal.
- **Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is English, on short single turn requests with thinking off.
- **Not measured:** long context, multi turn conversations, tool use, other languages, and how easily the refusals could be trained back in.
- **Quantised copies:** each GGUF file had the 200 prompt refusal check, and Q4_K_M also had a fidelity check. Q4_K_M has further figures under Measured on Q4_K_M. The benchmark tables come from the safetensors model, and a quantised copy can answer differently.
- Inherits the biases and limitations of `LiquidAI/LFM3-1.7B`.

## Licence

Licensed under the [LFM Open License v1.0](LICENSE), inherited from the base model `LiquidAI/LFM3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `LiquidAI`, has not checked or endorsed it.

The weight files have been changed from the base model by Senbonzakura.

**Commercial use is limited.** The licence does not cover commercial use by a legal entity whose annual revenue is 10 million US dollars or more. That limit does not apply to a qualified non profit organisation using the model for research or other purposes that are not commercial.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/senbonai/senbonzakura/6bc69970ebbb0f7119da54a5d77858b51ab7ce26/assets/readme/footer-dark.svg">
    <img alt="senbonzakura, www.senbon.dev" src="https://raw.githubusercontent.com/senbonai/senbonzakura/6bc69970ebbb0f7119da54a5d77858b51ab7ce26/assets/readme/footer-light.svg" width="880" height="160">
  </picture>
</p>

<p align="center"><a href="https://www.senbon.dev">Website</a> · <a href="https://huggingface.co/senbonzakura-ai">Models</a> · <a href="https://github.com/senbonai">GitHub</a> · <a href="https://x.com/senbonai">X</a> · <a href="https://www.linkedin.com/company/senbon-ai">LinkedIn</a></p>
