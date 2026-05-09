import os
from colpali_engine.models import BiQwen2_5
from tqdm import tqdm
import torch
import json
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import AutoModel
from math import log2
from utils import resize_image, load_jina, get_embedding_jina, evaluate_at_k
import argparse
import json
from safetensors.torch import load_file

def get_pages_embeddings_for_eval(data, model_name, model, processor, use_title=False, page_head=None):
    get_embedding = get_embedding_jina
    
    pages_embeddings = []
    for item in tqdm(data):
        page_image_path = item["page"]
        page_image = [resize_image(page_image_path)]
        if use_title:
            title = [item["title"]]
        else:
            title = None
        page_embedding = get_embedding(model, processor, "image", page_image, "eval", titles=title)
        pages_embeddings.append(page_embedding[0])
    pages_embeddings = torch.stack(pages_embeddings)
    if page_head is not None:
        pages_embeddings = page_head(pages_embeddings)
    return pages_embeddings

def get_images_embeddings_for_eval(data, model_name, model, processor, use_title=False, frag_head=None):
    get_embedding = get_embedding_jina

    images_embeddings = []
    for item in tqdm(data):
        image_path = item["content"]
        image = [resize_image(image_path)]
        if use_title:
            title = [item["title"]]
        else:
            title = None
        image_embedding = get_embedding(model, processor, "image", image, "eval", titles=title)
        images_embeddings.append(image_embedding[0])
    images_embeddings = torch.stack(images_embeddings)
    if frag_head is not None:
        images_embeddings = frag_head(images_embeddings)
    return images_embeddings

def get_texts_embeddings_for_eval(data, model_name, model, processor, use_title=False, frag_head=None):
    get_embedding = get_embedding_jina

    texts_embeddings = []
    for item in tqdm(data):
        text = [item["content"]]
        if use_title:
            title = [item["title"]]
        else:
            title = None
        text_embedding = get_embedding(model, processor, "text-passage", text, "eval", titles=title)
        texts_embeddings.append(text_embedding[0])
    texts_embeddings = torch.stack(texts_embeddings)
    if frag_head is not None:
        texts_embeddings = frag_head(texts_embeddings)
    return texts_embeddings

def get_query_embedding_for_eval(query, model_name, model, processor, query_head=None):
    get_embedding = get_embedding_jina

    query_embedding = get_embedding(model, processor, "text-query", [query], "eval")[0]
    if query_head is not None:
        query_embedding = query_head(query_embedding.unsqueeze(0))[0]
    return query_embedding

def get_metrics(metrics, retrieved, golden_context, similarities_with_golden):
    for k in [1, 5, 10, 20, 50, 100]:
        ndcg, mrr, recall = evaluate_at_k(retrieved, golden_context, k)
        metrics["ndcg"][str(k)].append(ndcg)
        metrics["mrr"][str(k)].append(mrr)
        metrics["recall"][str(k)].append(recall)
        metrics["similarity"][str(k)].append(similarities_with_golden[:k].mean().item())
    return metrics

def calculate_average_metrics(metrics):
    avg_metrics = {}
    for metric_name, values in metrics.items():
        avg_metrics[metric_name] = {}
        for k, v in values.items():
            avg_metrics[metric_name][k] = sum(v) / len(v) if v else 0.0
    return avg_metrics

def evaluate(data, model_name, eval_type, use_title, use_head):
    page_head = None
    frag_head = None
    query_head = None
    if model_name == "jina":
        model, processor = load_jina("../../pretrained_models/jina-embeddings-v4", mode="eval")
    else:
        print(f"Loading model from {model_name}")
        state_dict = load_file(os.path.join(model_name, "adapter_model.safetensors"))
        state_dict = {k.replace(".retrieval", ".default.retrieval"): v for k, v in state_dict.items()}
        model, processor = load_jina("../../pretrained_models/jina-embeddings-v4", mode="eval")
        model.load_state_dict(state_dict, strict=False)
        
        if use_head:
            print("Loading heads")
            page_head = torch.nn.Linear(2048, 2048)
            frag_head = torch.nn.Linear(2048, 2048)
            query_head = torch.nn.Linear(2048, 2048)
            head_state = load_file(os.path.join(model_name, "heads.safetensors"))
            page_head.load_state_dict({
                "weight": head_state["page_head.weight"],
                "bias": head_state["page_head.bias"]
            })

            frag_head.load_state_dict({
                "weight": head_state["frag_head.weight"],
                "bias": head_state["frag_head.bias"]
            })
            query_head.load_state_dict({
                "weight": head_state["query_head.weight"],
                "bias": head_state["query_head.bias"]
            })
            page_head = page_head.cuda()
            frag_head = frag_head.cuda()
            query_head = query_head.cuda()

    # get embeddings
    if "page" in eval_type:
        new_data = []
        current_pages = []
        for item in data:
            page = item["page"]
            if page not in current_pages:
                current_pages.append(page)
                item_queries = item["queries"]
                for qq in item_queries:
                    qq["type"] = item["type"]
                new_data.append({
                    "type": "page",
                    "id": item["page"],
                    "title": item["title"],
                    "page": item["page"],
                    "queries": item_queries
                })
            else:
                for nd in new_data[::-1]:
                    if nd["page"] == page:
                        item_queries = item["queries"]
                        for qq in item_queries:
                            qq["type"] = item["type"]
                        nd["queries"].extend(item_queries)
                        break
        data = new_data
        all_embeddings = get_pages_embeddings_for_eval(data, model_name, model, processor, use_title, page_head)
    elif eval_type == "chunk":
        image_data = [item for item in data if item["type"] == "image"]
        table_data = [item for item in data if item["type"] == "table"]
        text_data = [item for item in data if item["type"] == "text"]
        data = image_data + table_data + text_data
        image_embeddings = get_images_embeddings_for_eval(image_data, model_name, model, processor, use_title, frag_head)
        table_embeddings = get_images_embeddings_for_eval(table_data, model_name, model, processor, use_title, frag_head)
        text_embeddings = get_texts_embeddings_for_eval(text_data, model_name, model, processor, use_title, frag_head)
        all_embeddings = torch.cat([image_embeddings, table_embeddings, text_embeddings], dim=0)
    else:
        raise ValueError(f"Unknown eval type: {eval_type}")
    
    all_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}
    image_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}
    table_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}
    text_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}
    english_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}
    chinese_metrics = {"ndcg": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "mrr": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "recall": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []},
                   "similarity": {"1": [], "5": [], "10": [], "20": [], "50": [], "100": []}}

    query2retrieved = {}

    for index, item in enumerate(tqdm(data)):
        item_id = item["id"]
        title = item["title"]
        golden_index = index
        queries = item["queries"]
        item_type = item["type"]
        if "cn_documents" in item["page"]:
            language = "chinese"
        else:
            language = "english"

        for query in queries:
            if item_type == "page":
                query_type = query["type"]
            else:
                query_type = item_type
            query = query["query"]
            query_embedding = get_query_embedding_for_eval(query, model_name, model, processor, query_head)
            similarities = torch.nn.functional.cosine_similarity(all_embeddings, query_embedding.unsqueeze(0), dim=1)
            topk_similarities, topk_indices = torch.topk(similarities, k=100, largest=True)
            retrieved = [data[i] for i in topk_indices.tolist()]
            golden_context = data[golden_index]
            golden_embedding = all_embeddings[golden_index]
            retrieved_embeddings = all_embeddings[topk_indices]
            similarities_with_golden = torch.nn.functional.cosine_similarity(retrieved_embeddings, golden_embedding.unsqueeze(0), dim=1)
            
            if query_type == "image":
                image_metrics = get_metrics(image_metrics, retrieved, golden_context, similarities_with_golden)
            elif query_type == "table":
                table_metrics = get_metrics(table_metrics, retrieved, golden_context, similarities_with_golden)
            elif query_type == "text":
                text_metrics = get_metrics(text_metrics, retrieved, golden_context, similarities_with_golden)
            
            if language == "english":
                english_metrics = get_metrics(english_metrics, retrieved, golden_context, similarities_with_golden)
            elif language == "chinese":
                chinese_metrics = get_metrics(chinese_metrics, retrieved, golden_context, similarities_with_golden)
            
            all_metrics = get_metrics(all_metrics, retrieved, golden_context, similarities_with_golden)

            retrieved_ids = [ctx["id"] for ctx in retrieved]
            query2retrieved[query] = {
                "golden_id": golden_context["id"],
                "retrieved_ids": retrieved_ids,
                "similarities": topk_similarities.tolist()
            }

    avg_all_metrics = calculate_average_metrics(all_metrics)
    avg_image_metrics = calculate_average_metrics(image_metrics)
    avg_table_metrics = calculate_average_metrics(table_metrics)
    avg_text_metrics = calculate_average_metrics(text_metrics)
    avg_english_metrics = calculate_average_metrics(english_metrics)
    avg_chinese_metrics = calculate_average_metrics(chinese_metrics)

    # Print results to console
    print(f"Evaluation results for model {model_name} on {eval_type}:")
    print("Overall Metrics:")
    print(json.dumps(avg_all_metrics, indent=4, ensure_ascii=False))
    print("Image Metrics:")
    print(json.dumps(avg_image_metrics, indent=4, ensure_ascii=False))
    print("Table Metrics:")
    print(json.dumps(avg_table_metrics, indent=4, ensure_ascii=False))
    print("Text Metrics:")
    print(json.dumps(avg_text_metrics, indent=4, ensure_ascii=False))
    print("English Metrics:")
    print(json.dumps(avg_english_metrics, indent=4, ensure_ascii=False))
    print("Chinese Metrics:")
    print(json.dumps(avg_chinese_metrics, indent=4, ensure_ascii=False))

    # Write results to a txt file
    model_name = model_name[2:]
    with open(os.path.join(model_name, f"{eval_type}_retrieval_performance.txt"), "w", encoding="utf-8") as txt_file:
        txt_file.write(f"Evaluation results for model {model_name} on {eval_type}:\n")
        txt_file.write("Overall Metrics:\n")
        txt_file.write(json.dumps(avg_all_metrics, indent=4, ensure_ascii=False) + "\n")
        txt_file.write("Image Metrics:\n")
        txt_file.write(json.dumps(avg_image_metrics, indent=4, ensure_ascii=False) + "\n")
        txt_file.write("Table Metrics:\n")
        txt_file.write(json.dumps(avg_table_metrics, indent=4, ensure_ascii=False) + "\n")
        txt_file.write("Text Metrics:\n")
        txt_file.write(json.dumps(avg_text_metrics, indent=4, ensure_ascii=False) + "\n")
        txt_file.write("English Metrics:\n")
        txt_file.write(json.dumps(avg_english_metrics, indent=4, ensure_ascii=False) + "\n")
        txt_file.write("Chinese Metrics:\n")
        txt_file.write(json.dumps(avg_chinese_metrics, indent=4, ensure_ascii=False) + "\n")

    return (avg_all_metrics, avg_image_metrics, avg_table_metrics, avg_text_metrics, avg_english_metrics, avg_chinese_metrics)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="./data/dataset/test.json", help="Path to the evaluation dataset")
    parser.add_argument("--model_name", type=str, default="jina", help="Model name or path")
    parser.add_argument("--eval_type", type=str, default="page", choices=["page", "chunk"], help="Evaluation type: page or chunk")
    parser.add_argument("--use_title", action="store_true", help="Whether to use title in embeddings")
    parser.add_argument("--use_head", action="store_true", help="Whether to use head in embeddings")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    with open(args.data_path, "r") as f:
        data = json.load(f)
    model_name = args.model_name
    eval_type = args.eval_type
    use_title = args.use_title
    use_head = args.use_head
    evaluate(data, model_name, eval_type, use_title, use_head)   
