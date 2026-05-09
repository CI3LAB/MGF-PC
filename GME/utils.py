import torch
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import AutoModel
from math import log2
from collections import OrderedDict
from gme_inference import GmeQwen2VL
from peft import LoraConfig, TaskType, get_peft_model, PeftModel

def lora_setting(model):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=32,
        lora_alpha=32,
        lora_dropout=0.1
    )
    model = get_peft_model(model, config)
    return model

'''
Utility functions for processing
'''

def resize_image(input_path, max_size=768):
    img = Image.open(input_path).convert("RGB")
    w, h = img.size
    scale = max_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = img.resize((new_w, new_h), Image.LANCZOS)
    return img_resized

'''
Utility functions for loading models and getting embeddings
'''

def load_gme(model_path, mode):
    gme_path = "../../pretrained_models/gme-Qwen2-VL-2B-Instruct"
    model = GmeQwen2VL(
        gme_path
    )
    if mode == "eval":
        if model_path != gme_path:
            model.base = PeftModel.from_pretrained(model.base, model_id=model_path)
        model.base = model.base.cuda()
        model.base.eval()
        return model, None
    else:
        if model_path != gme_path:
            model.base = PeftModel.from_pretrained(model.base, model_id=model_path)
        else:
            model.base = lora_setting(model.base)
        return model, None

def process_image(model, processor, images, mode):
    if mode == "eval":
        outputs = model.get_fused_embeddings(images=images)
    else:
        outputs = model.get_fused_embeddings_for_train(images=images)
    return outputs

def process_text(model, processor, texts, mode):
    if mode == "eval":
        outputs = model.get_fused_embeddings(texts=texts)
    else:
        outputs = model.get_fused_embeddings_for_train(texts=texts)
    return outputs

def get_embedding_gme(model, processor, modal, inputs, mode):
    if mode == "eval":
        if modal == "image":
            embeddings = process_image(model, processor, inputs, mode="eval")
        elif modal == "text-passage":
            embeddings = process_text(model, processor, inputs, mode="eval")
        elif modal == "text-query":
            embeddings = process_text(model, processor, inputs, mode="eval")
        else:
            raise ValueError(f"Unknown modal type: {modal}")
        return embeddings
    else:
        if modal == "image":
            embeddings = process_image(model, processor, inputs, mode="train")
        elif "text" in modal:
            embeddings = process_text(model, processor, inputs, mode="train")
        else:
            raise ValueError(f"Unknown modal type: {modal}")
        return embeddings

'''
Utility functions for evaluation metrics
'''

def ndcg_at_k(retrieved, golden_context, k):
    retrieved = [ctx["id"] for ctx in retrieved]
    golden_id = golden_context["id"]
    dcg = 0.0
    for i, ctx in enumerate(retrieved[:k], start=1):
        if ctx == golden_id:
            dcg = 1.0 / (log2(i + 1))  # gain = 1 if hit
            break
    # IDCG = 1 since only one relevant item
    idcg = 1.0
    return dcg / idcg

def mrr_at_k(retrieved, golden_context, k):
    retrieved = [ctx["id"] for ctx in retrieved]
    golden_id = golden_context["id"]
    for i, ctx in enumerate(retrieved[:k], start=1):
        if ctx == golden_id:
            return 1.0 / i
    return 0.0
    
def recall_at_k(retrieved, golden_context, k):
    retrieved = [ctx["id"] for ctx in retrieved]
    golden_id = golden_context["id"]
    for ctx in retrieved[:k]:
        if ctx == golden_id:
            return 1.0  # since only one relevant context
    return 0.0

def evaluate_at_k(retrieved, golden_context, k):
    ndcg = ndcg_at_k(retrieved, golden_context, k)
    mrr = mrr_at_k(retrieved, golden_context, k)
    recall = recall_at_k(retrieved, golden_context, k)
    return ndcg, mrr, recall

'''
Utility functions for training
'''

def unique_fragments_and_pages(batch):
    """
    batch: list of samples (each sample contains frag_id, type, page, content, query, answer)
    Return:
      frag_list: list of unique fragments (dict with frag_id, type, page, content)
      frag_id2idx: dict mapping frag_id -> index in frag_list
      page_list: list of unique pages (page_path)
      page_path2idx: dict mapping page_path -> index
      query_records: list over queries (each record holds q_text, a_text, frag_idx, page_idx)
    """
    frag_id2idx = {}
    frag_list = []
    page_path2idx = {}
    page_list = []

    query_records = []
    for sample in batch:
        fid = sample["frag_id"]
        if fid not in frag_id2idx:
            frag_id2idx[fid] = len(frag_list)
            frag_list.append({
                "frag_id": fid,
                "type": sample["type"],
                "title": sample["title"],
                "page": sample["page"],
                "content": sample["content"]
            })
        # ensure page in page list
        page = sample["page"]
        if page not in page_path2idx:
            page_path2idx[page] = len(page_list)
            page_list.append({
                "page_path": page,
                "title": sample["title"]
            })

        query_records.append({
            "query": sample["query"],
            "answer": sample["answer"],
            "frag_idx": frag_id2idx[fid],
            "page_idx": page_path2idx[page]
        })

    # frag_to_page_idx: list mapping frag idx -> page idx
    frag_to_page_idx = [ page_path2idx[f["page"]] for f in frag_list ]
    frag_types = [ f["type"] for f in frag_list ]

    return {
        "frag_list": frag_list,
        "frag_id2idx": frag_id2idx,
        "page_list": page_list,
        "page_path2idx": page_path2idx,
        "query_records": query_records,
        "frag_to_page_idx": frag_to_page_idx,
        "frag_types": frag_types
    }