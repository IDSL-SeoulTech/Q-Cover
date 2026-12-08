# Evaluation

All benchmarks are evaluated with the bundled [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (v0.2.0) harness, with batch size 1 and greedy decoding. Datasets are downloaded automatically from Hugging Face on first use — no manual data preparation is required.

## Environment variables

- `HF_HOME` — Hugging Face cache location. Some task loaders read it directly, so set it explicitly (e.g. `export HF_HOME=~/.cache/huggingface`).
- `HF_TOKEN` — a Hugging Face access token. Several task loaders request an authenticated download, so run `huggingface-cli login` once or export the token before the first evaluation.
- `OPENAI_API_KEY` — required only for MMBench (en/cn), which uses a GPT judge (`gpt-4o-mini`). All other benchmarks are rule-scored.

## Benchmarks

| Script | lmms-eval task | Split | Metric |
|---|---|---|---|
| `gqa.sh` | `gqa` | testdev balanced | accuracy |
| `mmbench.sh` | `mmbench_en_dev` | dev | GPT-judged accuracy |
| `mmbench_cn.sh` | `mmbench_cn_dev` | dev | GPT-judged accuracy |
| `mme.sh` | `mme` | test | perception + cognition total score |
| `pope.sh` | `pope` | test (3 splits pooled) | F1 |
| `sqa.sh` | `scienceqa_img` | test (image subset) | accuracy |
| `vizwiz.sh` | `vizwiz_vqa_val` | val | accuracy |
| `seed.sh` | `seedbench_img` | test (image subset) | accuracy |
| `mmstar.sh` | `mmstar` | val | average accuracy |
| `ai2d.sh` | `ai2d` | test | accuracy |
| `textvqa.sh` | `textvqa_val` | val | accuracy |
| `vqav2.sh` | `vqav2_val` | val | accuracy |

Notes:
- `mmstar` is a custom port of the official lmms-eval task to v0.2.0, bundled under `tasks/` and registered automatically by `scripts/eval_entry.py`.
- `vqav2_val` restricts the dataset download to the validation shards (about 7 GB instead of the full 45 GB release).
- `seedbench_img` filters SEED-Bench to its image subset.

## Commands

Each script takes the retained visual token number as its single argument:

```bash
# LLaVA-1.5 (576 visual tokens before pruning); paper budgets: 32 / 64 / 128
CUDA_VISIBLE_DEVICES=0 bash scripts/v1_5/eval/${DATASET}.sh ${VISUAL_TOKEN_NUMBER}

# LLaVA-NeXT (2,880 visual tokens before pruning); paper budgets: 160 / 320 / 640
CUDA_VISIBLE_DEVICES=0 bash scripts/next/eval/${DATASET}.sh ${VISUAL_TOKEN_NUMBER}
```

The LLaVA-NeXT scripts set `QCOVER_LLAVA_NEXT_FIX2880=1`, which fixes the anyres tiling to 672x672 (5 tiles x 576 = 2,880 visual tokens per image) so that the pruning ratio is identical for every image.

Results (`results.json` plus per-sample logs) are written under `./logs/<model>/<benchmark>/vtn_<N>/`. All pruning hyperparameters default to the paper configuration inside the plugin (`plugin/llava_qcover.py`); the scripts only pass the model, the backbone and the token budget.
