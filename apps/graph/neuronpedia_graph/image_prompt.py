"""Image + text prompts for attribution graphs.

Puts the image into the (already chat-templated) prompt where the model's own template would, runs
the processor, and returns the token ids plus the non-token inputs that circuit-tracer's
``multimodal_inputs`` takes. The placement is read off the chat template, not hardcoded per model.
"""

from __future__ import annotations

import base64
import binascii
import io
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 20 * 1024 * 1024
# Image graphs hold every active feature at every patch, so they are capped to fit memory and time:
# ~4-5 min for gemma-3-4b-it on a 24 GB GPU, inside the webapp's 5-minute window.
IMAGE_MAX_BATCH_SIZE = int(os.getenv("IMAGE_MAX_BATCH_SIZE", "2"))
IMAGE_MAX_FEATURE_NODES = int(os.getenv("IMAGE_MAX_FEATURE_NODES", "500"))
# Caps dynamic-resolution processors (Qwen-VL); 448x448 is 256 tokens, like Gemma 3.
IMAGE_MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", str(448 * 448)))

_PROBE_TEXT = "\x00probe\x00"


class ImageInputError(ValueError):
    """The request's image cannot be used; reported to the caller as a 400."""


@dataclass(frozen=True)
class ImagePrompt:
    input_ids: torch.Tensor  # 1-D, image placeholders included
    forward_kwargs: dict[str, torch.Tensor]  # pixel_values and the family's companions
    image_token_id: int
    image_positions: list[int]
    grid_rows: int
    grid_cols: int

    @property
    def text_token_count(self) -> int:
        return int(self.input_ids.shape[0]) - len(self.image_positions)

    def metadata(self, image_base64: str) -> dict[str, Any]:
        """``metadata.image_input`` of the graph JSON, read by the webapp."""
        return {
            "image_base64": image_base64,
            "image_token_id": self.image_token_id,
            "image_positions": self.image_positions,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
        }


def decode_image(image_base64: str) -> Image.Image:
    """Decode a base64 image (optionally a ``data:`` URL) to RGB."""
    data = image_base64.split(",", 1)[1] if image_base64.startswith("data:") else image_base64
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ImageInputError("image_base64 is not valid base64") from e
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageInputError(f"image is {len(raw)} bytes; the limit is {MAX_IMAGE_BYTES}")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ImageInputError("image_base64 is not a readable image") from e


@lru_cache(maxsize=2)
def load_processor(model_id: str) -> Any:
    """The model's processor, loaded once; dynamic-resolution ones are capped at IMAGE_MAX_PIXELS."""
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    if getattr(getattr(processor, "image_processor", None), "merge_size", None):
        processor = AutoProcessor.from_pretrained(model_id, max_pixels=IMAGE_MAX_PIXELS)
    if getattr(processor, "image_processor", None) is None or getattr(processor, "image_token_id", None) is None:
        raise ImageInputError(f"{model_id} has no image processor; image input needs a vision-language model")
    return processor


def image_insertion(processor: Any) -> tuple[str, str]:
    """``(prefix, placeholder)``: the template puts ``placeholder`` right after ``prefix``."""

    def render(content: list[dict[str, str]]) -> str:
        return processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False)

    with_image = render([{"type": "image"}, {"type": "text", "text": _PROBE_TEXT}])
    text_only = render([{"type": "text", "text": _PROBE_TEXT}])
    prefix_len = len(os.path.commonprefix([with_image, text_only]))
    suffix_len = len(os.path.commonprefix([with_image[::-1], text_only[::-1]]))
    placeholder = with_image[prefix_len : len(with_image) - suffix_len]
    if not placeholder or _PROBE_TEXT in placeholder:
        raise ImageInputError("could not find where this model's chat template puts an image")
    return with_image[:prefix_len], placeholder


def insert_image(prompt: str, prefix: str, placeholder: str, bos: str | None) -> str:
    """``prompt`` with ``placeholder`` where the chat template would put an image."""
    if prompt.startswith(prefix):
        return prefix + placeholder + prompt[len(prefix) :]
    # The rendered template may open without the BOS the prompt carries.
    if bos and prompt.startswith(bos + prefix):
        head = bos + prefix
        return head + placeholder + prompt[len(head) :]
    if bos and prompt.startswith(bos):
        return bos + placeholder + prompt[len(bos) :]
    return placeholder + prompt


def _grid(n_positions: int, grid_thw: torch.Tensor | None = None, merge_size: int = 1) -> tuple[int, int]:
    """Patch grid rows/cols: from ``image_grid_thw`` (Qwen-VL), else square (Gemma 3), else one row."""
    if grid_thw is not None:
        _, h, w = (int(v) for v in grid_thw[0])
        rows, cols = h // merge_size, w // merge_size
        if rows * cols == n_positions:
            return rows, cols
    side = math.isqrt(n_positions)
    return (side, side) if side * side == n_positions else (1, n_positions)


def build_image_prompt(
    model_id: str,
    prompt: str,
    image_base64: str,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    bos: str | None,
) -> ImagePrompt:
    """Put the image into ``prompt`` (already chat-templated, BOS included) and run the processor."""
    image = decode_image(image_base64)
    processor = load_processor(model_id)
    prefix, placeholder = image_insertion(processor)
    text = insert_image(prompt, prefix, placeholder, bos)
    batch = processor(text=[text], images=[image], add_special_tokens=False, return_tensors="pt")
    input_ids = batch["input_ids"][0].to(device)
    forward_kwargs = {
        key: (value.to(device, dtype) if value.is_floating_point() else value.to(device))
        for key, value in batch.items()
        if key not in ("input_ids", "attention_mask")
    }
    image_token_id = int(processor.image_token_id)
    image_positions = (input_ids == image_token_id).nonzero().flatten().tolist()
    if not image_positions:
        raise ImageInputError("the processor placed no image tokens in the prompt")
    merge_size = int(getattr(processor.image_processor, "merge_size", 1) or 1)
    rows, cols = _grid(len(image_positions), batch.get("image_grid_thw"), merge_size)
    return ImagePrompt(
        input_ids=input_ids,
        forward_kwargs=forward_kwargs,
        image_token_id=image_token_id,
        image_positions=image_positions,
        grid_rows=rows,
        grid_cols=cols,
    )
