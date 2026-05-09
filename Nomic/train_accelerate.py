import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
import time
from tqdm import tqdm
from transformers import set_seed
from dataset import RAGFragmentDataset
from dataset import RAGCollator
import random
import numpy as np
from encoder import UniversalEncoder
import shutil
from safetensors.torch import save_file

from losses import (
    page_level_loss,
    fragment_level_loss,
    qa_contrastive_loss,
)
from utils import (
    unique_fragments_and_pages,
    load_colpali
)
from grad_cache import GradCache

def seed_everything(seed):
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_losses_batch(query_embs, frag_embs, page_embs, answer_embs, meta, cfg):
    """
    Wrap the losses functions. meta contains:
      - query_to_frag_idx (list length Nq)
      - query_to_page_idx (list length Nq)
      - query_to_answer_idx (list length Nq) (-1 for none)
      - frag_to_page_idx (list length Nf)
      - frag_types (list length Nf) strings "text"/"image"/"table"
    """
    device = query_embs.device
    # prepare tensors
    q2f = torch.tensor(meta["query_to_frag_idx"], dtype=torch.long, device=device)
    q2p = torch.tensor(meta["query_to_page_idx"], dtype=torch.long, device=device)
    q2a = torch.tensor(meta["query_to_answer_idx"], dtype=torch.long, device=device)
    # frag2p = torch.tensor(meta["frag_to_page_idx"], dtype=torch.long, device=device)
    # map frag_types to ids
    t2i = {"text":0, "image":1, "table":2}
    frag_type_ids = torch.tensor([t2i[t] for t in meta["frag_types"]], dtype=torch.long, device=device)

    loss_page = page_level_loss(query_embs, page_embs, q2p, temperature=cfg.temperature)
    loss_frag = fragment_level_loss(query_embs, frag_embs, q2f, frag_type_ids, temperature=cfg.temperature)
    loss_qa = qa_contrastive_loss(query_embs, answer_embs, q2a, temperature=cfg.temperature) if answer_embs is not None else torch.tensor(0.0, device=device)

    total = cfg.weight_page * loss_page + cfg.weight_frag * loss_frag + cfg.weight_qa * loss_qa
    return {
        "total": total,
        "loss_page": loss_page,
        "loss_frag": loss_frag,
        "loss_qa": loss_qa,
    }

def grad_cache_loss_fn(*embeddings, loss_meta, accelerator):
    query_embs, answer_embs, text_frag_embs, image_frag_embs, page_embs = embeddings

    frag_list = loss_meta["frag_list"]
    meta_for_loss = loss_meta["meta_for_loss"]
    args = loss_meta["args"]
    
    frag_embs_merged = []
    text_idx, image_idx = 0, 0
    for frag in frag_list:
        if frag["type"] == "text":
            frag_embs_merged.append(text_frag_embs[text_idx])
            text_idx += 1
        else:
            frag_embs_merged.append(image_frag_embs[image_idx])
            image_idx += 1
    
    if not frag_embs_merged:
        frag_embs = torch.empty(0, query_embs.shape[1], device=query_embs.device, dtype=query_embs.dtype)
    else:
        frag_embs = torch.stack(frag_embs_merged, dim=0)
        frag_embs = frag_embs.to(query_embs.device)
        
    losses = compute_losses_batch(query_embs, frag_embs, page_embs, answer_embs, meta_for_loss, args)
    return losses['total']

def dict_list_splitter(model_input, chunk_size):
    """
    Splits a dictionary containing a list into smaller chunks of dictionaries.
    """
    # get the key which contains the list to be split
    key_to_split = None
    if 'texts' in model_input: key_to_split = 'texts'
    elif 'image_paths' in model_input: key_to_split = 'image_paths'
    elif 'page_image_paths' in model_input: key_to_split = 'page_image_paths'
    
    if key_to_split is None:
        raise ValueError("Cannot find a list to split in model_input")
        
    list_to_split = model_input[key_to_split]
    # split titles simultaneously (if exists)
    titles_to_split = model_input.get('titles')

    chunks = []
    for i in range(0, len(list_to_split), chunk_size):
        chunk_dict = model_input.copy()
        chunk_dict[key_to_split] = list_to_split[i:i + chunk_size]
        if titles_to_split is not None:
            chunk_dict['titles'] = titles_to_split[i:i + chunk_size]
        chunks.append(chunk_dict)
    return chunks

def train(args):
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(mixed_precision=args.mixed_precision, gradient_accumulation_steps=args.gradient_accumulation_steps, kwargs_handlers=[ddp_kwargs])
    device = accelerator.device

    # dataset & loader
    train_ds = RAGFragmentDataset(args.train_path)
    collator = RAGCollator()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    # model & optimizer
    model, processor = load_colpali(args.model_name, "train")
    
    if not model.active_adapters():
        raise ValueError("No adapter found in the model.")
    
    # The LoRA weights are frozen by default. We need to unfreeze them to fine-tune the model.
    for name, param in model.named_parameters():
        if "lora" in name:
            if args.freeze_model:
                param.requires_grad = False
            else:
                param.requires_grad = True

    if args.freeze_model:
        model = model.eval()

    # prepare with accelerate
    universal_encoder = UniversalEncoder(model, processor, use_head=args.use_head)
    tuned_parameters = []
    if not args.freeze_model:
        tuned_parameters = [{'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay}]
    if args.use_head:
        tuned_parameters += [
            {'params': universal_encoder.query_head.parameters(), 'lr': args.head_lr, 'weight_decay': args.weight_decay},
            {'params': universal_encoder.page_head.parameters(), 'lr': args.head_lr, 'weight_decay': args.weight_decay},
            {'params': universal_encoder.frag_head.parameters(), 'lr': args.head_lr, 'weight_decay': args.weight_decay}
        ]
    optimizer = torch.optim.AdamW(tuned_parameters)
    model, optimizer, train_loader, universal_encoder = accelerator.prepare(model, optimizer, train_loader, universal_encoder)
    # universal_encoder = accelerator.prepare(universal_encoder)

    cache = GradCache(
        models=[universal_encoder] * 5,  # query, answer, text_frag, image_frag, page
        chunk_sizes=args.chunk_size,
        loss_fn=grad_cache_loss_fn,
        split_input_fn=dict_list_splitter,
        fp16=(args.mixed_precision == 'fp16'),
        scaler=accelerator.scaler
    )

    global_step = 0
    
    try:
        for epoch in range(args.epochs):
            with tqdm(total=len(train_loader), desc=f"Epoch {epoch+1}", disable=not accelerator.is_main_process) as pbar:
                for step, batch in enumerate(train_loader):
                    # batch is list of samples (size = args.batch_size)
                    # 1) build unique fragments/pages and index mappings
                    meta = unique_fragments_and_pages(batch)
                    frag_list = meta["frag_list"]  # list of dicts with content/type
                    page_list = meta["page_list"]

                    # 2) build query list & answer list aligned with queries (Nq = len(batch))
                    queries = [ rec["query"] for rec in meta["query_records"] ]
                    answers = [ rec["answer"] for rec in meta["query_records"] ]
                    frag_text_titles = [frag["title"] for frag in frag_list if frag["type"] == "text"]
                    frag_image_titles = [frag["title"] for frag in frag_list if frag["type"] != "text"]

                    # 3) fragment contents list (for embedding)
                    text_inputs = [f["content"] for f in frag_list if f["type"] == "text"]
                    frag_text_titles = [f["title"] for f in frag_list if f["type"] == "text"]
                    
                    image_inputs = [f["content"] for f in frag_list if f["type"] != "text"]
                    frag_image_titles = [f["title"] for f in frag_list if f["type"] != "text"]

                    page_contents = [pl["page_path"] for pl in page_list]
                    page_titles = [pl["title"] for pl in page_list]

                    # 4) meta data for loss computation
                    Nq = len(meta["query_records"])
                    query_to_frag_idx = [rec["frag_idx"] for rec in meta["query_records"]]
                    query_to_page_idx = [rec["page_idx"] for rec in meta["query_records"]]
                    query_to_answer_idx = [i if meta["query_records"][i]["answer"] is not None else -1 for i in range(Nq)]
                    
                    meta_for_loss = {
                        "query_to_frag_idx": query_to_frag_idx,
                        "query_to_page_idx": query_to_page_idx,
                        "query_to_answer_idx": query_to_answer_idx,
                        "frag_to_page_idx": meta["frag_to_page_idx"],
                        "frag_types": meta["frag_types"]
                    }
                    
                    loss_meta_for_cache = {
                        "frag_list": frag_list,
                        "meta_for_loss": meta_for_loss,
                        "args": args
                    }

                    # 5) prepare model inputs
                    model_inputs = []
                    # a. Queries
                    model_inputs.append({'input_type': 'text', 'texts': queries, 'text_type': 'text-query', 'titles': None, 'use_title': False})
                    # b. Answers
                    model_inputs.append({'input_type': 'text', 'texts': answers, 'text_type': 'text-answer', 'titles': None, 'use_title': False})
                    # c. Text Fragments
                    model_inputs.append({'input_type': 'text', 'texts': text_inputs, 'text_type': 'text-passage', 'titles': frag_text_titles, 'use_title': args.use_title})
                    # d. Image Fragments
                    model_inputs.append({'input_type': 'image', 'image_paths': image_inputs, 'titles': frag_image_titles, 'use_title': args.use_title})
                    # e. Pages
                    model_inputs.append({'input_type': 'page', 'page_image_paths': page_contents, 'titles': page_titles, 'use_title': args.use_title})

                    # 6) GradCache forward and backward
                    optimizer.zero_grad()
                    loss = cache(*model_inputs, no_sync_except_last=True, loss_meta=loss_meta_for_cache, accelerator=accelerator)

                    # 7) Optimization step
                    optimizer.step()
                    global_step += 1
                    
                    pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                    pbar.update(1)
    except KeyboardInterrupt:
        accelerator.wait_for_everyone()  # 确保所有进程同步退出
        print("Interrupted by user. Cleaning up...")
        exit()

    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_universal_encoder = accelerator.unwrap_model(universal_encoder)
    if not Path(args.output_dir).exists() and accelerator.is_main_process:
        Path(args.output_dir).mkdir(parents=True)
    if accelerator.is_main_process:
        unwrapped_model.save_pretrained(args.output_dir)
        if args.use_head:
            head_state_dict = {
                "page_head.weight": unwrapped_universal_encoder.page_head.weight,
                "page_head.bias": unwrapped_universal_encoder.page_head.bias,
                "frag_head.weight": unwrapped_universal_encoder.frag_head.weight,
                "frag_head.bias": unwrapped_universal_encoder.frag_head.bias,
                "query_head.weight": unwrapped_universal_encoder.query_head.weight,
                "query_head.bias": unwrapped_universal_encoder.query_head.bias
            }
            save_file(head_state_dict, Path(args.output_dir) / "heads.safetensors")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--train_path", type=str, required=True)
    p.add_argument("--model_name", type=str, default="colpali")
    p.add_argument("--output_dir", type=str, default="./out")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--chunk_size", type=int, default=4, help="Chunk size for GradCache")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--use_title", action="store_true", help="Whether to use titles in encoding")
    p.add_argument("--use_head", action="store_true", help="Whether to use additional linear head for embeddings")
    p.add_argument("--freeze_model", action="store_true", help="Whether to freeze the model parameters")
    p.add_argument("--head_lr", type=float, default=1e-4)
    # loss weights
    p.add_argument("--weight_page", type=float, default=1.0)
    p.add_argument("--weight_frag", type=float, default=1.0)
    p.add_argument("--weight_qa", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.07)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    seed_everything(args.seed)
    train(args)
