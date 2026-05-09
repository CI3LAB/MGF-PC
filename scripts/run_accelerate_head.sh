#!/usr/bin/env bash
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_ASYNC_ERROR_HANDLING=1
train_path="PATH/TO/TRAIN/DATA"
chunk_size=4
epochs=1
batch_size=128
temperature=0.02
lr=3e-4
head_lr=1e-4
data_path="PATH/TO/TEST/DATA"
model_name="./output_model"
output_dir="./output_model_head"
accelerate launch --num_processes 2 --num_machines 1 train_accelerate.py \
    --train_path "${train_path}" \
    --model_name "${model_name}" \
    --output_dir "${output_dir}" \
    --batch_size "${batch_size}" \
    --chunk_size "${chunk_size}" \
    --epochs "${epochs}" \
    --temperature "${temperature}" \
    --lr "${lr}" \
    --head_lr "${head_lr}" \
    --weight_page 1.0 \
    --weight_frag 1.0 \
    --weight_qa 1.0 \
    --freeze_model \
    --use_head
for eval_type in "page" "chunk"; do
    python evaluation.py \
        --data_path "${data_path}" \
        --model_name "${output_dir}" \
        --eval_type "${eval_type}" \
        --use_head
done