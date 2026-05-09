import torch
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import AutoModel
from math import log2
import logging
from collections import OrderedDict
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from qwen_vl_utils.vision_process import process_vision_info
import torch.nn.functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel, Qwen3VLModel, Qwen3VLConfig
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from qwen3_vl_embedding import Qwen3VLForEmbedding

def lora_setting(model):
    config = LoraConfig(
        task_type=None,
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

def format_model_input(
    text = None,
    image = None,
    max_length = 1800,
    min_pixels = 4 * 32 * 32,
    max_pixels = 384 * 32 * 32
):
    default_instruction = "Represent the user's input."

    # Initialize conversation with system prompts
    content = []
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": default_instruction}]},
        {"role": "user", "content": content}
    ]

    # Add text, image, or video content to conversation
    if not text and not image:
        content.append({'type': 'text', 'text': "NULL"})
        return conversation

    if image:
        image_content = None
        if isinstance(image, Image.Image):
            image_content = image
        else:
            raise TypeError(f"Unrecognized image type: {type(image)}")

        # Add image input details to content
        if image_content:
            content.append({
                'type': 'image', 'image': image_content,
                "min_pixels": min_pixels,
                "max_pixels": max_pixels
            })

    if text:
        content.append({'type': 'text', 'text': text})

    return conversation

# Preprocess input conversations for model consumption
def preprocess_inputs(conversations, processor):
    text = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=False
    )

    try:
        images, video_inputs, video_kwargs = process_vision_info(
            conversations, image_patch_size=16,
            return_video_metadata=True, return_video_kwargs=True
        )
    except Exception as e:
        images = None
        video_inputs = None
        video_kwargs = {'do_sample_frames': False}
        text = processor.apply_chat_template(
            [{'role': 'user', 'content': [{'type': 'text', 'text': 'NULL'}]}], 
            add_generation_prompt=True, tokenize=False
        )

    if video_inputs is not None:
        videos, video_metadata = zip(*video_inputs)
        videos = list(videos)
        video_metadata = list(video_metadata)
    else:
        videos, video_metadata = None, None

    inputs = processor(
        text=text, images=images, videos=videos, video_metadata=video_metadata, truncation=True, 
        max_length=1800, padding=True, do_resize=False, return_tensors='pt',
        **video_kwargs
    )
    return inputs

# Pool the last hidden state by attention mask for embeddings
def pooling_last(hidden_state, attention_mask):
    flipped_tensor = attention_mask.flip(dims=[1])
    last_one_positions = flipped_tensor.argmax(dim=1)
    col = attention_mask.shape[1] - last_one_positions - 1
    row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[row, col]

# Process inputs to generate normalized embeddings
def process(inputs, model, processor, normalize = True):
    conversations = [format_model_input(
        text=ele.get('text'),
        image=ele.get('image')
    ) for ele in inputs]

    processed_inputs = preprocess_inputs(conversations, processor)
    processed_inputs = {k: v.to(model.device) for k, v in processed_inputs.items()}

    outputs = model(**processed_inputs)
    outputs = {
        'last_hidden_state': outputs.last_hidden_state,
        'attention_mask': processed_inputs.get('attention_mask')
    }
    embeddings = pooling_last(outputs['last_hidden_state'], outputs['attention_mask'])

    # Normalize the embeddings if specified
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=-1)

    return embeddings

def load_qwen(model_path, mode):
    qwen_path = "../../pretrained_models/Qwen3-VL-Embedding-2B"
    model = Qwen3VLForEmbedding.from_pretrained(
            qwen_path, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
    processor = Qwen3VLProcessor.from_pretrained(
            qwen_path, padding_side='right'
    )
    if mode == "eval":
        if model_path != qwen_path:
            model.model = PeftModel.from_pretrained(model.model, model_id=model_path)
        model.model = model.model.cuda()
        model.model.eval()
        return model, processor
    else:
        if model_path != qwen_path:
            model.model = PeftModel.from_pretrained(model.model, model_id=model_path)
        else:
            model.model = lora_setting(model.model)
        return model, processor

def process_image(model, processor, images, mode):
    inputs = []
    for img in images:
        inputs.append({"image": img})
    if mode == "eval":
        with torch.no_grad():
            all_outputs = process(inputs, model, processor, normalize=True)
    else:
        all_outputs = process(inputs, model, processor, normalize=True)
    return all_outputs

def process_text(model, processor, texts, mode):
    inputs = []
    for text in texts:
        inputs.append({"text": text})
    if mode == "eval":
        with torch.no_grad():
            all_outputs = process(inputs, model, processor, normalize=True)
    else:
        all_outputs = process(inputs, model, processor, normalize=True)
    return all_outputs

def process_query(model, processor, queries, mode):
    inputs = []
    for query in queries:
        inputs.append({"text": query})
    if mode == "eval":
        with torch.no_grad():
            all_outputs = process(inputs, model, processor, normalize=True)
    else:
        all_outputs = process(inputs, model, processor, normalize=True)
    return all_outputs

def get_embedding_qwen(model, processor, modal, inputs, mode):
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