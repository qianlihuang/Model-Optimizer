#!/bin/bash

# Model-Optimizer EAGLE Training Script for DeepSeek-V3.2
# This script converts the base model to an EAGLE model and fine-tunes the head.

BASE_MODEL="/data/models/DeepSeek-V3.2"
DATASET="/data/datasets/training_data.jsonl"
OUTPUT_DIR="./ckpts/deepseek-v32-eagle"

# Launch training using Model-Optimizer's main.py
# We use the 'kimik2' decoder type which supports DeepSeek-V3's MLA architecture.
python main.py \
    --model_name_or_path $BASE_MODEL \
    --data_path $DATASET \
    --output_dir $OUTPUT_DIR \
    --mode eagle3 \
    --eagle_decoder_type kimik2 \
    --eagle_config deepseek_v32_eagle_config.json \
    --bf16 True \
    --num_train_epochs 3 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-5 \
    --save_steps 1000 \
    --logging_steps 10 \
    --training_seq_len 4096 \
    --trust_remote_code True

# After training, export the model to HF format
python scripts/export_hf_checkpoint.py \
    --model_path $OUTPUT_DIR \
    --export_path ./export/deepseek-v32-eagle-hf
