#!/bin/bash

TOKEN=${1:-64}

python -m accelerate.commands.launch \
    --num_processes=1 \
    scripts/eval_entry.py \
    --model llava_qcover \
    --model_args pretrained=liuhaotian/llava-v1.5-7b,conv_template=vicuna_v1,target_retained_image_tokens=${TOKEN} \
    --tasks mmbench_cn_dev \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qcover_vtn_${TOKEN} \
    --output_path ./logs/llava_v1_5/mmbench_cn/vtn_${TOKEN}
