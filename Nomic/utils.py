from colpali_engine.models import BiQwen2_5
import torch
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import AutoModel
from qwen_processor import MM_Qwen2_5_Processor
from math import log2
from collections import OrderedDict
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

def load_colpali(model_path, mode, model_type="colpali"):
    if mode == "eval":
        model = BiQwen2_5.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",  # or "mps" if on Apple Silicon
            attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
        ).eval()
        colpali_origin_path = "../../pretrained_models/nomic-embed-multimodal-3b"
        processor = MM_Qwen2_5_Processor.from_pretrained(colpali_origin_path, model_type=model_type, max_num_visual_tokens=384)
        return model, processor
    else:
        model = BiQwen2_5.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map= None,  # None for accelerate, "auto" for others
            attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
        )
        colpali_origin_path = "../../pretrained_models/nomic-embed-multimodal-3b"
        processor = MM_Qwen2_5_Processor.from_pretrained(colpali_origin_path, model_type=model_type, max_num_visual_tokens=384)
        return model, processor

def get_embedding_colpali(model, processor, modal, inputs, mode, titles=None):
    if mode == "eval":
        if modal == "image":
            batch = processor.process_images(inputs, titles=titles).to(model.device)
            with torch.no_grad():
                embeddings = model(**batch)
            return embeddings
        elif "text" in modal:
            if modal == "text-passage":
                batch = processor.process_texts(inputs, text_type="passage", titles=titles).to(model.device)
            elif modal == "text-query":
                batch = processor.process_texts(inputs, text_type="query").to(model.device)
            else:
                raise ValueError(f"Unknown text modal type: {modal}")
            with torch.no_grad():
                embeddings = model(**batch)
            return embeddings
        else:
            raise ValueError(f"Unknown modal type: {modal}")
    else:
        if modal == "image":
            batch = processor.process_images(inputs, titles=titles)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            embeddings = model(**batch)
            return embeddings
        elif "text" in modal:
            if modal == "text-passage":
                batch = processor.process_texts(inputs, text_type="passage", titles=titles)
            elif modal == "text-query":
                batch = processor.process_texts(inputs, text_type="query")
            elif modal == "text-answer":
                batch = processor.process_texts(inputs, text_type="answer")
            else:
                raise ValueError(f"Unknown text modal type: {modal}")
            batch = {k: v.to(model.device) for k, v in batch.items()}
            embeddings = model(**batch)
            return embeddings
        else:
            raise ValueError(f"Unknown modal type: {modal}")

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