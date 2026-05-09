import json
import os
from torch.utils.data import Dataset
from typing import List, Dict

class RAGFragmentDataset(Dataset):
    def __init__(self, json_path: str):
        assert os.path.exists(json_path), f"json file not found: {json_path}"
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.samples = []
        for item in data:
            qs = item["queries"]
            if len(qs) == 0:
                continue
            else:
                for i, qa in enumerate(qs):
                    self.samples.append({
                        "frag_id": item["id"],
                        "type": item["type"],
                        "title": item["title"],
                        "page": item["page"],
                        "content": item["content"],
                        "query": qa["query"],
                        "answer": qa["answer"]
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

class RAGCollator:
    def __call__(self, batch: List[Dict]):
        # batch: list of samples from dataset (each is a dict)
        return batch