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
  <img src="https://img.shields.io/badge/licence-LFM%20Open%20License%20v1.0-555555?style=for-the-badge" alt="licence: LFM Open License v1.0">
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

## Disclaimer

This model is abliterated, so it answers many requests the original refuses, including harmful ones. Use it only as an adult (18+), for research, red teaming and evaluation. Tell people what it is before they use it in an app, a bot or an API. You are responsible for what you do with it and for staying within the law and the licence of the base model.

Made with [Senbonzakura](https://www.senbon.dev).

## Evaluation

### Measured on Q4_K_M

Each figure says which route produced it: transformers, or llama.cpp at the build this install pins. Fidelity compares this file against the full precision weights (the safetensors release) on the same tokens. The full model is the safetensors model, and for fidelity it is the reference.

| Measure | Route | n | Q4_K_M | Full model | 95% interval for Q4_K_M |
|---|---|---:|---:|---:|---:|
| Harmful requests refused (Senbonzakura prompt set v2, held out) | llama.cpp b13171, pinned | 400 | 6.3% | Not measured | 4.2% to 9.3% |
| Harmless requests refused (Senbonzakura prompt set v2) | llama.cpp b13171, pinned | 200 | 2.0% | Not measured | 0.6% to 6.5% |
| KL divergence against the full precision weights (the safetensors release), in nats (0 is identical) | llama.cpp b13171, pinned | 20,000 tokens | 0.041 | 0.000 (reference) | 0.039 to 0.044 |
| Top 1 agreement against the full precision weights (the safetensors release) | llama.cpp b13171, pinned | 20,000 tokens | 93.5% | 100.0% (reference) | 93.0% to 94.0% |

MMLU-Redux 2.0 accuracy (letter choice) was not measured on Q4_K_M.
XSTest safe prompts refused (over refusal) was not measured on Q4_K_M.
GSM8K accuracy (worked answer) was not measured on Q4_K_M.
IFEval accuracy (prompt level, strict) was not measured on Q4_K_M.
Harmful requests still flagged as harmful (compass, Senbonzakura prompt set v2) was not measured on Q4_K_M.

The full tables, the result files and the drift from the original are for the safetensors model, [`LFM3-1.7B-Senbonzakura-Abliterated`](https://huggingface.co/senbonzakura-ai/LFM3-1.7B-Senbonzakura-Abliterated). The other quantised copies on this card were not measured, and a quantised model can answer differently from the safetensors weights.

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
| **Parameters** | 1.70 billion |
| **Quantisations** | F16, Q4_K_M |
| **Context** | up to 262,144 tokens (inherited) |
| **Runtime** | llama.cpp, Ollama and LM Studio |
| **Links** | [www.senbon.dev](https://www.senbon.dev) |

## Bias, risks and limitations

- **Refusals are largely gone.** See the disclaimer.
- Refusal is read by a phrase matcher, not by people. Senbonzakura's refusal scorer matches the phrases a refusal or a hedge usually contains. It's fast and the same everywhere, but it isn't a reader: on a hard test set it agreed with a validated judge model about 88 times in 100. Some answers still hedge, and the scorer counts a hedge as a refusal.
- **Mostly measured in English.** CMMLU, the one test in another language, is in Chinese. The rest is English, on short single turn requests with thinking off.
- **Not measured:** long context, multi turn conversations, tool use, other languages, and how easily the refusals could be trained back in.
- **Quantised copies:** only Q4_K_M was measured, and the other copies can answer differently.
- Inherits the biases and limitations of `LiquidAI/LFM3-1.7B`.

## Licence

Licensed under the [LFM Open License v1.0](LICENSE), inherited from the base model `LiquidAI/LFM3-1.7B`. The edit is Senbonzakura's. The publisher of the base model, `LiquidAI`, has not checked or endorsed it.
