<div align="center">

<h1>Q-Cover: Query-Axis Coverage Optimization for<br>Visual Evidence Retention in MLLM Token Pruning</h1>

<p><em>A training-free visual token pruning method that keeps the visual evidence for <b>every aspect</b> of the question, not only the dominant one.</em></p>

<p>
<b>Wonjun Hwang</b><sup>1</sup> &nbsp;·&nbsp; <b>NamJoon Kim</b><sup>2</sup> &nbsp;·&nbsp; <b>Hyun Kim</b><sup>1*</sup>
</p>

<p>
<sup>1</sup>Seoul National University of Science and Technology &nbsp;&nbsp; <sup>2</sup>Korea Electronics Technology Institute<br>
<sub><sup>*</sup>Corresponding author</sub>
</p>

<p>
<a href="#-citation"><img src="https://img.shields.io/badge/AAAI-2027-1f6feb.svg" alt="AAAI 2027"></a>
<a href="#-citation"><img src="https://img.shields.io/badge/Paper-coming%20soon-b31b1b.svg" alt="Paper"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-yellow.svg" alt="License: Apache 2.0"></a>
<img src="https://img.shields.io/badge/Python-3.10-3776ab.svg?logo=python&logoColor=white" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.1.2-ee4c2c.svg?logo=pytorch&logoColor=white" alt="PyTorch 2.1.2">
<img src="https://img.shields.io/badge/Training--free-✓-2ea44f.svg" alt="Training-free">
</p>

<img src="assets/teaser.png" width="58%" alt="Query aspect undercoverage: FastV, CDPruner and DivPrune versus Q-Cover">

<p><sub><b>Query aspect undercoverage.</b> Scalar-collapsed selections (a, b) concentrate on the dominant aspect, and query-blind diversity (c) spends the budget on irrelevant regions. Q-Cover covers the aspects of the question evenly.</sub></p>

</div>

## 🔥 Highlights

- **A new failure mode, and a metric for it.** We formalize *Query Aspect Undercoverage (QAU)*: pruned token sets lose the visual evidence for some aspects of the question. *Query Aspect Coverage (QAC)* measures it at the aspect level.
- **Selection in the query space.** Each visual token is described by its signed responses along the query axes. Redundant axes are whitened, and tokens are chosen by greedy log-determinant maximization so that they cover complementary aspects.
- **Training-free and pre-LLM.** No fine-tuning and no change to the LLM. Selection runs once, after the projector and before the first LLM layer.
- **Strong under tight budgets.** On LLaVA-NeXT-7B, Q-Cover keeps **99.2%** of the full-token performance with **11.1%** of the visual tokens, with **6.35×** fewer FLOPs, **3.77×** faster TTFT and a **7.70×** smaller KV cache.
- **Evaluated broadly.** Four image MLLM backbones, one video MLLM and 18 tasks.

## 📰 News

- **[2026.12]** Code for LLaVA-1.5 and LLaVA-NeXT is released.
- Q-Cover is accepted to **AAAI 2027**. 🎉

### Release status

- [x] Q-Cover selector (`qcover/`)
- [x] LLaVA-1.5 and LLaVA-NeXT integration with evaluation scripts
- [ ] Qwen2-VL and InternVL3 integration
- [ ] Video-LLaVA integration
- [ ] QAC diagnostic code

## 👁️ Method

<div align="center">
<img src="assets/overview.png" width="100%" alt="Overview of Q-Cover">
</div>

A question to an MLLM usually asks about several things at once: objects, their attributes and their relations. Existing pruning methods collapse the question into one relevance scalar per token, or measure diversity only in the visual feature space, so the token budget drifts toward the dominant aspect. Q-Cover selects tokens in three steps.

**❶ Query-axis descriptor.** The LLM input embeddings of the $m$ question tokens serve as query axes $\hat{t}_1, \dots, \hat{t}_m$. Each visual token $\hat{x}_i$ (normalized, image mean removed) is represented by its signed responses to all axes, scaled by a coarse CLIP relevance gate $g_i \in [0, 1]$:

$$z_i = \sqrt{g_i}\,\big[\langle \hat{t}_1, \hat{x}_i \rangle, \dots, \langle \hat{t}_m, \hat{x}_i \rangle\big]^{\top} \in \mathbb{R}^{m}$$

**❷ Query-axis whitening.** Repeated or similar question tokens would count the same query direction several times. The descriptors are whitened with the shrunk Gram matrix of the axes ($\rho = 0.15$):

$$G_\rho = (1-\rho)\,G + \rho\,\frac{\mathrm{tr}(G)}{m} I_m, \qquad \tilde{z}_i = \frac{1}{\sqrt{m}}\, G_\rho^{-1/2} z_i$$

**❸ D-optimal selection.** Q-Cover keeps the $B$ tokens whose descriptors span complementary response directions ($\lambda = 10^{-3}$), solved greedily:

$$S^{*} = \underset{|S| = B}{\arg\max}\ \log\det\Big(\lambda I_m + \sum_{i \in S} \tilde{z}_i \tilde{z}_i^{\top}\Big)$$

### Diagnosing undercoverage with QAC

<div align="center">
<img src="assets/qac_coverage.png" width="62%" alt="Query Aspect Coverage on LLaVA-NeXT">
<p><sub><b>Aspect-level evidence coverage on LLaVA-NeXT.</b> (a) Mean-QAC, Tail-QAC and Covered Aspect Rate at an 11.1% token budget. (b) Covered Aspect Rate across token budgets.</sub></p>
</div>

QAC measures, for each aspect of a question, how much of its top evidence tokens survive pruning. Existing methods lose evidence unevenly across aspects, and the loss grows as the budget shrinks. Q-Cover keeps the highest coverage at every budget.

## 📊 Results

Average retention is the mean per-task performance relative to the unpruned model.

**LLaVA-NeXT-7B** (2,880 visual tokens), average retention over 10 image benchmarks:

| Method | Venue | 640 tokens (↓77.8%) | 320 tokens (↓88.9%) | 160 tokens (↓94.4%) |
|---|:---:|:---:|:---:|:---:|
| VisPruner | ICCV 2025 | 99.1% | 95.3% | 89.9% |
| DART | EMNLP 2025 | 98.0% | 95.2% | 89.9% |
| DivPrune | CVPR 2025 | 98.9% | 96.2% | 93.0% |
| FlowCut | NeurIPS 2025 | 100.5% | 97.1% | 93.7% |
| CDPruner | NeurIPS 2025 | 100.2% | 98.0% | 95.8% |
| PruneSID | ICLR 2026 | 97.5% | 96.2% | 91.6% |
| CoIn | CVPR 2026 | 98.9% | 97.1% | 93.5% |
| **Q-Cover (ours)** | AAAI 2027 | **101.1%** | **99.2%** | **96.8%** |

<details>
<summary><b>Per-benchmark scores of Q-Cover on LLaVA-NeXT-7B</b></summary>
<br>

| Tokens | GQA | MMB | MMB-CN | MME | POPE | SQA | SEED | MMStar | VQAv2 | TextVQA | Avg. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 2880 (full) | 62.5 | 64.5 | 55.1 | 1877.0 | 86.8 | 67.6 | 69.7 | 34.9 | 79.5 | 64.1 | 100% |
| 640 | 62.4 | 66.7 | 57.5 | 1858.6 | 87.4 | 68.5 | 69.0 | 38.3 | 78.3 | 61.2 | 101.1% |
| 320 | 61.8 | 64.9 | 56.6 | 1841.3 | 87.0 | 68.0 | 67.9 | 37.6 | 77.0 | 56.6 | 99.2% |
| 160 | 60.5 | 64.9 | 55.2 | 1801.0 | 87.4 | 67.1 | 66.7 | 36.2 | 75.3 | 51.2 | 96.8% |

</details>

<details>
<summary><b>Other backbones: Qwen2-VL-7B and InternVL3-8B</b></summary>
<br>

Average retention over 7 image benchmarks (AI2D, MME, POPE, SQA, VizWiz, SEED, MMStar).

| Backbone | Method | 512 tokens | 256 tokens | 128 tokens |
|---|---|:---:|:---:|:---:|
| Qwen2-VL-7B (1,296 tokens) | DivPrune | 96.8% | 93.4% | 89.8% |
| | CDPruner | 98.2% | 95.0% | 91.4% |
| | **Q-Cover (ours)** | **98.6%** | **96.3%** | **92.7%** |
| InternVL3-8B (1,280 tokens) | DivPrune | 99.7% | 96.3% | 92.4% |
| | CDPruner | 98.2% | 94.8% | 91.9% |
| | **Q-Cover (ours)** | **100.1%** | **96.7%** | **93.1%** |

</details>

<details>
<summary><b>Efficiency on LLaVA-NeXT-7B (320 of 2,880 tokens, measured on POPE)</b></summary>
<br>

| | Total time | TTFT | FLOPs | KV cache |
|---|:---:|:---:|:---:|:---:|
| Full tokens | 50:53 | 322.9 ms | 45.4 T | 1470.9 MiB |
| **Q-Cover** | **15:43** (3.24×) | **85.6 ms** (3.77×) | **7.16 T** (6.35×) | **190.9 MiB** (7.70×) |

</details>

Results on LLaVA-1.5, referring expression grounding (RefCOCO/+/g) and video understanding (Video-LLaVA) are reported in the paper.

## ⚙️ Setup

### Environment

1. Clone this repository.
```bash
git clone https://github.com/IDSL-SeoulTech/Q-Cover.git
cd Q-Cover
```

2. Install the necessary packages.
```bash
conda create -n qcover python=3.10 -y
conda activate qcover
pip install -e .
```

### Model

Download the corresponding [LLaVA](https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md) checkpoints from [Hugging Face](https://huggingface.co/liuhaotian) 🤗 (they are also fetched automatically on first run):

| Version | LLM | Checkpoint |
|----------|:----------:|:-----------:|
| LLaVA-1.5 | Vicuna-7B | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b) |
| LLaVA-1.5 | Vicuna-13B | [liuhaotian/llava-v1.5-13b](https://huggingface.co/liuhaotian/llava-v1.5-13b) |
| LLaVA-1.6 (LLaVA-NeXT) | Vicuna-7B | [liuhaotian/llava-v1.6-vicuna-7b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b) |
| LLaVA-1.6 (LLaVA-NeXT) | Vicuna-13B | [liuhaotian/llava-v1.6-vicuna-13b](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-13b) |

### Data

Evaluation runs on the bundled [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (v0.2.0) harness. Benchmark datasets are downloaded automatically from Hugging Face on first use. Set `HF_HOME` to control the cache location. Details for each benchmark are in [EVAL.md](EVAL.md).

## 📋 Evaluation

Each script takes the retained visual token number as its single argument:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/${DATASET}.sh ${VISUAL_TOKEN_NUMBER}
```

For example, to evaluate Q-Cover with 64 visual tokens retained on POPE with LLaVA-1.5:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/pope.sh 64
```

For LLaVA-NeXT, use the scripts in `scripts/next/eval` with the global token budget (2,880 visual tokens before pruning). For example, to evaluate with 320 retained tokens on GQA:
```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/next/eval/gqa.sh 320
```

For the 13B models, replace the `pretrained` checkpoint inside the script (`llava-v1.5-7b` → `llava-v1.5-13b`). All pruning hyperparameters are unchanged.

| Backbone | Visual tokens before pruning | Budgets used in the paper |
|---|:---:|:---:|
| LLaVA-1.5 | 576 | 128 / 64 / 32 |
| LLaVA-NeXT | 2,880 | 640 / 320 / 160 |

Available benchmarks: `gqa`, `mmbench`, `mmbench_cn`, `mme`, `pope`, `sqa`, `vizwiz`, `seed`, `mmstar`, `ai2d`, `textvqa`, `vqav2`. The benchmark-to-task mapping, metrics and required environment variables are in [EVAL.md](EVAL.md).

## 🧩 Code structure

```
Q-Cover
├── qcover/                      # the selector, a standalone package
│   ├── relevance_gate.py        #   CLIP EoT relevance gate
│   ├── query_axis_descriptor.py #   query-axis descriptor and whitening
│   ├── logdet_selection.py      #   greedy log-det (D-optimal) selection
│   ├── selector.py              #   qcover_select: the full pipeline
│   └── config.py                #   PruningConfig (budget, rho, lambda)
├── plugin/llava_qcover.py       # lmms-eval model wrapper for LLaVA + Q-Cover
├── llava/                       # LLaVA with the pre-LLM hook ([qcover] annotations)
├── lmms_eval/                   # bundled lmms-eval v0.2.0
├── tasks/mmstar/                # MMStar task ported to lmms-eval v0.2.0
└── scripts/                     # evaluation scripts (v1_5/, next/)
```

The hook sits in `prepare_inputs_labels_for_multimodal`, after the projector and before the first LLM layer. The integration points are marked with `[qcover]` annotations, mainly in [`llava_arch.py`](llava/model/llava_arch.py), [`clip_encoder.py`](llava/model/multimodal_encoder/clip_encoder.py) and [`llava_llama.py`](llava/model/language_model/llava_llama.py).

The selector can also be called on its own:

```python
from qcover import PruningConfig, qcover_select

config = PruningConfig(method="qcover", target_retained_image_tokens=64)
keep = qcover_select(
    config,
    final_image_features=image_features,    # (N, D_llm)  post-projector visual tokens
    llm_text_embeds=question_embeds,        # (M, D_llm)  LLM input embeddings of the question
    clip_image_joint_final=clip_patch_emb,  # (N, D_clip) CLIP joint-space patch embeddings
    clip_text_eot=clip_text_emb,            # (D_clip,)   CLIP end-of-text embedding
)                                           # -> sorted indices of the B retained tokens
```

## 🔖 Citation

If you find Q-Cover useful for your research, please consider citing our paper:

<!-- TODO: add volume and pages once the proceedings are out. -->
```bibtex
@inproceedings{hwang2027qcover,
  title     = {Q-Cover: Query-Axis Coverage Optimization for Visual Evidence Retention in MLLM Token Pruning},
  author    = {Hwang, Wonjun and Kim, NamJoon and Kim, Hyun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🎟️ License

The Q-Cover implementation is released under the [Apache 2.0 license](LICENSE). Bundled third-party components keep their original licenses. [LLaVA](llava/) is Apache 2.0. [lmms-eval](lmms_eval/LICENSE) uses the MIT license for its main pipeline structure and Apache 2.0 for its models and tasks. The original copyright and license notices are retained in the bundled files.

## 🏅 Acknowledgement

We appreciate the open-source efforts of [LLaVA](https://github.com/haotian-liu/LLaVA) and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval).
