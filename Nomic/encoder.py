import os
import torch
from pathlib import Path
from utils import (
    unique_fragments_and_pages,
    resize_image,
    load_colpali,
    get_embedding_colpali
)
from safetensors.torch import save_file

class UniversalEncoder(torch.nn.Module):
    def __init__(self, model, processor, use_head=False, embedding_dim=2048):
        super().__init__()
        self.model = model
        self.processor = processor
        self.use_head = use_head
        if use_head:
            self.query_head = torch.nn.Linear(2048, embedding_dim)
            self.page_head = torch.nn.Linear(2048, embedding_dim)
            self.frag_head = torch.nn.Linear(2048, embedding_dim)
            self.identity_init(self.query_head)
            self.identity_init(self.page_head)
            self.identity_init(self.frag_head)
    
    def identity_init(self, layer):
        torch.nn.init.eye_(layer.weight)
        torch.nn.init.zeros_(layer.bias)

    def forward(self, **kwargs):
        input_type = kwargs.pop("input_type")
        if input_type == 'text':
            return self.get_texts_embeddings(model=self.model, processor=self.processor, **kwargs)
        elif input_type == 'image':
            return self.get_image_embeddings(model=self.model, processor=self.processor, **kwargs)
        elif input_type == 'page':
            return self.get_page_embeddings(model=self.model, processor=self.processor, **kwargs)
        else:
            raise ValueError(f"Unknown input_type for UniversalEncoder: {input_type}")

    def get_page_embeddings(self, page_image_paths, titles, model, processor, use_title=False):
        page_images = [resize_image(p) for p in page_image_paths]
        page_embeddings = get_embedding_colpali(model, processor, "image", page_images, "train", titles=titles if use_title else None)
        if self.use_head:
            page_embeddings = self.page_head(page_embeddings)
        return page_embeddings

    def get_image_embeddings(self, image_paths, titles, model, processor, use_title=False):
        images = [resize_image(p) for p in image_paths]
        images_embeddings = get_embedding_colpali(model, processor, "image", images, "train", titles=titles if use_title else None)
        if self.use_head:
            images_embeddings = self.frag_head(images_embeddings)
        return images_embeddings

    def get_texts_embeddings(self, texts, titles, text_type, model, processor, use_title=False):
        text_embeddings = get_embedding_colpali(model, processor, text_type, texts, "train", titles=titles if use_title else None)
        if self.use_head:
            text_embeddings = self.query_head(text_embeddings) if text_type == "query" else self.frag_head(text_embeddings)
        return text_embeddings