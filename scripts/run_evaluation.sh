#!/usr/bin/env bash
data_path="PATH/TO/TEST/DATA"
model_name="./output_model_head"
for eval_type in "page" "chunk"; do
    CUDA_VISIBLE_DEVICES='1' python evaluation.py \
        --data_path "${data_path}" \
        --model_name "${model_name}" \
        --eval_type "${eval_type}" \
        --use_head
done