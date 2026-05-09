from typing import ClassVar, List, Optional, Tuple, Union

import torch
from PIL import Image
from transformers import BatchEncoding, BatchFeature
from transformers.models.qwen2_vl import Qwen2VLProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor

class MM_Qwen2_5_Processor(BaseVisualRetrieverProcessor, Qwen2VLProcessor):  # noqa: N801
    """
    Processor for Qwen2.5.

    Args:
        *args: Variable length argument list to be passed to the parent `Qwen2VLProcessor` class.
        max_num_visual_tokens: The maximum number of visual tokens that can be processed by the model.
        **kwargs: Arbitrary keyword arguments to be passed to the parent `Qwen2VLProcessor` class.
    """

    colpali_visual_prompt_prefix: ClassVar[str] = (
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>"
    )
    jina_visual_prompt_prefix: ClassVar[str] = (
        "<|im_start|>user\nImage: <|vision_start|><|image_pad|><|vision_end|><|im_end|><|endoftext|>"
    )

    title_colpali_visual_prompt_prefix: ClassVar[str] = (
        "<|im_start|>user\nTitle: {}\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>"
    )
    title_jina_visual_prompt_prefix: ClassVar[str] = (
        "<|im_start|>user\nTitle: {}\nImage: <|vision_start|><|image_pad|><|vision_end|><|im_end|><|endoftext|>"
    )

    query_prompt_prefix: ClassVar[str] = "Query: "
    passage_prompt_prefix: ClassVar[str] = "Passage: "
    answer_prompt_prefix: ClassVar[str] = "Answer: "
    query_augmentation_token: ClassVar[str] = "<|endoftext|>"
    image_token: ClassVar[str] = "<|image_pad|>"

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer.padding_side = "left"
        self.model_type = kwargs.get("model_type", "colpali")

    @classmethod
    def from_pretrained(
        cls,
        *args,
        device_map: Optional[str] = None,
        **kwargs,
    ):
        instance = super().from_pretrained(
            *args,
            device_map=device_map,
            **kwargs,
        )

        if "max_num_visual_tokens" in kwargs:
            instance.image_processor.max_pixels = kwargs["max_num_visual_tokens"] * 28 * 28
            instance.image_processor.size["longest_edge"] = instance.image_processor.max_pixels

        return instance

    def process_images(
        self,
        images: List[Image.Image],
        titles: List[str] = None
    ) -> Union[BatchFeature, BatchEncoding]:
        """
        Process images for ColQwen2.5.

        Args:
            images: List of PIL images.
        """
        if self.model_type == "colpali":
            if titles is not None:
                visual_prompt_prefix = [self.title_colpali_visual_prompt_prefix.format(title) for title in titles]
            else:
                visual_prompt_prefix = self.colpali_visual_prompt_prefix
        elif self.model_type == "jina":
            if titles is not None:
                visual_prompt_prefix = [self.title_jina_visual_prompt_prefix.format(title) for title in titles]
            else:
                visual_prompt_prefix = self.jina_visual_prompt_prefix
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        images = [image.convert("RGB") for image in images]

        if isinstance(visual_prompt_prefix, list):
            prompts = visual_prompt_prefix
        else:
            prompts = [visual_prompt_prefix] * len(images)

        batch_doc = self(
            text=prompts,
            images=images,
            padding="longest",
            return_tensors="pt",
        )

        # NOTE: The following adjustment ensures correct behavior with DDP on multiple GPUs.
        offsets = batch_doc["image_grid_thw"][:, 1] * batch_doc["image_grid_thw"][:, 2]  # (batch_size,)

        # Split the pixel_values tensor into a list of tensors, one per image
        pixel_values = list(
            torch.split(batch_doc["pixel_values"], offsets.tolist())
        )  # [(num_patches_image_0, pixel_values), ..., (num_patches_image_n, pixel_values)]

        # Pad the list of pixel_value tensors to the same length along the sequence dimension
        batch_doc["pixel_values"] = torch.nn.utils.rnn.pad_sequence(
            pixel_values, batch_first=True
        )  # (batch_size, max_num_patches, pixel_values)

        # image_token_counts = [int(n.item()) for n in offsets]

        # print("Image token counts:", image_token_counts)

        return batch_doc

    def process_texts(self, texts: List[str], text_type=None, titles: List[str] = None) -> Union[BatchFeature, BatchEncoding]:
        """
        Process texts for ColQwen2.5.

        Args:
            texts: List of input texts.

        Returns:
            Union[BatchFeature, BatchEncoding]: Processed texts.
        """
        suffix = self.query_augmentation_token * 10
        if titles is not None:
            if text_type == "query":
                texts = ["Title: " + title + "\n" + self.query_prompt_prefix + text + suffix for title, text in zip(titles, texts)]
            elif text_type == "passage":
                texts = ["Title: " + title + "\n" + self.passage_prompt_prefix + text + suffix for title, text in zip(titles, texts)]
            elif text_type == "answer":
                texts = ["Title: " + title + "\n" + self.answer_prompt_prefix + text + suffix for title, text in zip(titles, texts)]
            else:
                raise ValueError(f"Unknown text type: {text_type}")
        else:
            if text_type == "query":
                texts = [self.query_prompt_prefix + text + suffix for text in texts]
            elif text_type == "passage":
                texts = [self.passage_prompt_prefix + text + suffix for text in texts]
            elif text_type == "answer":
                texts = [self.answer_prompt_prefix + text + suffix for text in texts]
            else:
                raise ValueError(f"Unknown text type: {text_type}")

        return self(
            text=texts,
            return_tensors="pt",
            padding="longest",
        )

    def score(
        self,
        qs: List[torch.Tensor],
        ps: List[torch.Tensor],
        device: Optional[Union[str, torch.device]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute the MaxSim score (ColBERT-like) for the given multi-vector query and passage embeddings.
        """
        return self.score_multi_vector(qs, ps, device=device, **kwargs)

    def get_n_patches(
        self,
        image_size: Tuple[int, int],
        spatial_merge_size: int,
    ) -> Tuple[int, int]:
        """
        Get the number of patches (n_patches_x, n_patches_y) that will be used to process an image of
        size (height, width) with the given patch size.

        The `spatial_merge_size` is the number of patches that will be merged spatially. It is stored in
        as a `Qwen2VLForConditionalGeneration` attribute under `model.spatial_merge_size`.
        """
        patch_size = self.image_processor.patch_size

        height_new, width_new = smart_resize(
            width=image_size[0],
            height=image_size[1],
            factor=patch_size * self.image_processor.merge_size,
            min_pixels=self.image_processor.size["shortest_edge"],
            max_pixels=self.image_processor.size["longest_edge"],
        )

        n_patches_x = width_new // patch_size // spatial_merge_size
        n_patches_y = height_new // patch_size // spatial_merge_size

        return n_patches_x, n_patches_y

    def get_image_mask(self, batch_images: BatchFeature) -> torch.Tensor:
        return batch_images.input_ids == self.image_token_id
