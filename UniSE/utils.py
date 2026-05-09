import torch
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import AutoModel
from math import log2
from collections import OrderedDict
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

def load_unise(model_path, mode):
    unise_path = "../../pretrained_models/BGE-VL-Screenshot"
    model = AutoModel.from_pretrained(unise_path, 
                trust_remote_code=True, 
                attn_implementation="flash_attention_2", 
                torch_dtype=torch.bfloat16
            )
    model.set_processor(unise_path, max_len=1800, min_image_token=4, max_image_token=384)
    if mode == "eval":
        if model_path != unise_path:
            model = PeftModel.from_pretrained(model, model_id=model_path)
        model = model.cuda()
        model.eval()
        return model, None
    else:
        if model_path != unise_path:
            model = PeftModel.from_pretrained(model, model_id=model_path)
        else:
            model = lora_setting(model)
        return model, None

def process_image(model, processor, images, mode):
    all_outputs = []
    for img in images:
        candidate_inputs = model.data_process(
            images=img,
            q_or_c="c"
        )
        if mode == "eval":
            with torch.no_grad():
                outputs = model(**candidate_inputs)
        else:
            outputs = model(**candidate_inputs)
        all_outputs.append(outputs)
    all_outputs = torch.cat(all_outputs, dim=0)
    return all_outputs

def process_text(model, processor, texts, mode):
    all_outputs = []
    for text in texts:
        candidate_inputs = model.data_process(
            text=text,
            q_or_c="c"
        )
        if mode == "eval":
            with torch.no_grad():
                outputs = model(**candidate_inputs)
        else:
            outputs = model(**candidate_inputs)
        all_outputs.append(outputs)
    all_outputs = torch.cat(all_outputs, dim=0)
    return all_outputs

def process_query(model, processor, queries, mode):
    all_outputs = []
    for query in queries:
        query_inputs = model.data_process(
            text=query,
            q_or_c="q",
            task_instruction="Represent the given query."
        )
        if mode == "eval":
            with torch.no_grad():
                outputs = model(**query_inputs)
        else:
            outputs = model(**query_inputs)
        all_outputs.append(outputs)
    all_outputs = torch.cat(all_outputs, dim=0)
    return all_outputs

def get_embedding_unise(model, processor, modal, inputs, mode):
    if mode == "eval":
        if modal == "image":
            embeddings = process_image(model, processor, inputs, mode="eval")
        elif modal == "text-passage":
            embeddings = process_text(model, processor, inputs, mode="eval")
        elif modal == "text-query":
            embeddings = process_query(model, processor, inputs, mode="eval")
        else:
            raise ValueError(f"Unknown modal type: {modal}")
        return embeddings
    else:
        if modal == "image":
            embeddings = process_image(model, processor, inputs, mode="train")
        elif modal == "text-query":
            embeddings = process_query(model, processor, inputs, mode="train")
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