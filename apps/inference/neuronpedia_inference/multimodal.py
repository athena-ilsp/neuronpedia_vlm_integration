"""Image + text prompts for vision-language models.

Turns ``(text, image)`` into token ids, display tokens and the extra forward inputs
(``pixel_values`` etc.) that ``capture_cache_async`` passes to the HF forward. With an image the
prompt becomes one chat user turn, image first, rendered by the model's own processor, so the
image placeholder is right for any model family. Text-only prompts are unchanged.
Eager backend only.
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from interp_engine import EagerModel, InterpModel
from PIL import Image, UnidentifiedImageError
from transformers import AutoProcessor

from neuronpedia_inference.engine_adapter import BackendUnsupported, backend_name
from neuronpedia_inference.schemas import ActivationImage

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
# Caps dynamic-resolution processors (Qwen-VL); 448x448 is 256 tokens, like Gemma 3.
IMAGE_MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", str(448 * 448)))


class MultimodalInputError(ValueError):
    """The request's image cannot be used. Endpoints return it as a 400."""


@dataclass(frozen=True)
class ImagePrompt:
    tokens: torch.Tensor  # [seq], image placeholders expanded
    str_tokens: list[str]
    forward_kwargs: dict[str, torch.Tensor]
    image_token: str
    image_token_positions: list[int]
    grid_rows: int | None
    grid_cols: int | None
    text_token_positions: list[int]
    has_unlocated_text: bool = False

    def template_positions(self) -> list[int]:
        """Positions added by the chat template (neither image nor user text); empty if the text was not found."""
        if self.has_unlocated_text:
            return []
        content = set(self.image_token_positions) | set(self.text_token_positions)
        return [i for i in range(len(self.str_tokens)) if i not in content]


@dataclass(frozen=True)
class PreparedPrompt:
    """A tokenized prompt, text-only or with an image."""

    tokens: torch.Tensor
    str_tokens: list[str]
    image: ImagePrompt | None = None

    @property
    def forward_kwargs(self) -> dict[str, torch.Tensor] | None:
        return None if self.image is None else self.image.forward_kwargs


def image_input_available(model: InterpModel) -> bool:
    """Eager backend on a checkpoint with a vision tower (reported by /capabilities)."""
    return isinstance(model, EagerModel) and getattr(model.hf_model.config, "vision_config", None) is not None


def decode_image(image_base64: str) -> Image.Image:
    """Decode a base64 image (bare or a ``data:`` URL) to RGB."""
    payload = image_base64.split(",", 1)[1] if image_base64.startswith("data:") else image_base64
    if len(payload) * 3 // 4 > MAX_IMAGE_BYTES:
        raise MultimodalInputError(f"Image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MiB.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as e:
        raise MultimodalInputError("Image is not valid base64.") from e
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise MultimodalInputError(f"Could not read the image: {e}") from e


def _locate_text(token_ids: list[int], text_ids: list[int], start: int) -> list[int]:
    """Positions of the last exact run of ``text_ids`` at or after ``start``; empty if none."""
    n = len(text_ids)
    for begin in range(len(token_ids) - n, start - 1, -1):
        if n and token_ids[begin : begin + n] == text_ids:
            return list(range(begin, begin + n))
    return []


@lru_cache(maxsize=2)
def _processor(hf_model_id: str) -> Any:
    """The model's processor, loaded once; dynamic-resolution ones are capped at IMAGE_MAX_PIXELS."""
    processor = AutoProcessor.from_pretrained(hf_model_id)
    if getattr(getattr(processor, "image_processor", None), "merge_size", None):
        processor = AutoProcessor.from_pretrained(hf_model_id, max_pixels=IMAGE_MAX_PIXELS)
    return processor


def _image_grid(processor: Any, batch: dict[str, Any], n_image_tokens: int) -> tuple[int | None, int | None]:
    """Patch grid rows/cols: from ``image_grid_thw`` (Qwen-VL), else square if the count is (Gemma 3)."""
    grid_thw = batch.get("image_grid_thw")
    if grid_thw is not None:
        t, h, w = (int(v) for v in grid_thw[0])
        merge = int(getattr(getattr(processor, "image_processor", None), "merge_size", 1) or 1)
        if t == 1 and (h // merge) * (w // merge) == n_image_tokens:
            return h // merge, w // merge
        return None, None
    side = math.isqrt(n_image_tokens)
    return (side, side) if side > 0 and side * side == n_image_tokens else (None, None)


def build_image_prompt(model: InterpModel, text: str, image_base64: str) -> ImagePrompt:
    """Tokenize ``text`` with one image as a chat user turn, image first."""
    if not isinstance(model, EagerModel):
        raise BackendUnsupported(f"Image input needs the eager backend, and this instance runs {backend_name(model)}.")
    image = decode_image(image_base64)
    processor = _processor(model.hf_model_id)
    image_token_id = getattr(processor, "image_token_id", None)
    if getattr(processor, "image_processor", None) is None or image_token_id is None:
        raise MultimodalInputError(f"{model.hf_model_id} does not take image input.")

    content: list[dict[str, str]] = [{"type": "image"}]
    if text:
        content.append({"type": "text", "text": text})
    try:
        chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
    except ValueError as e:
        raise MultimodalInputError(f"{model.hf_model_id} has no chat template to place an image in.") from e

    # The template already has the BOS.
    batch = dict(processor(text=[chat], images=[image], add_special_tokens=False, return_tensors="pt"))
    tokens = batch["input_ids"][0]
    forward_kwargs = {
        k: v.to(model.device, model.dtype) if v.is_floating_point() else v.to(model.device)
        for k, v in batch.items()
        if k not in ("input_ids", "attention_mask") and isinstance(v, torch.Tensor)
    }
    positions = (tokens == image_token_id).nonzero().flatten().tolist()
    rows, cols = _image_grid(processor, batch, len(positions))
    text_ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"] if text else []
    text_positions = _locate_text(tokens.tolist(), text_ids, start=positions[-1] + 1 if positions else 0)
    return ImagePrompt(
        tokens=tokens.to(model.device),
        str_tokens=model.to_str_tokens(tokens),
        forward_kwargs=forward_kwargs,
        image_token=processor.tokenizer.convert_ids_to_tokens(image_token_id),
        image_token_positions=positions,
        grid_rows=rows,
        grid_cols=cols,
        text_token_positions=text_positions,
        has_unlocated_text=bool(text_ids) and not text_positions,
    )


def prepare_prompt(model: InterpModel, text: str, image_base64: str | None, *, prepend_bos: bool) -> PreparedPrompt:
    """Tokenize as the endpoints always have, or with the image via the processor."""
    if image_base64 is not None:
        image = build_image_prompt(model, text, image_base64)
        return PreparedPrompt(tokens=image.tokens, str_tokens=image.str_tokens, image=image)
    tokens = model.to_tokens(text, prepend_bos=prepend_bos, truncate=False)[0]
    return PreparedPrompt(tokens=tokens, str_tokens=model.to_str_tokens(text, prepend_bos=prepend_bos))


def activation_image(image: ImagePrompt, dropped_leading: int = 0) -> ActivationImage:
    """The response's ``image`` block; positions shifted when the response dropped leading tokens (BOS)."""

    def shift(positions: list[int]) -> list[int]:
        return [p - dropped_leading for p in positions if p >= dropped_leading]

    return ActivationImage(
        image_token=image.image_token,
        token_positions=shift(image.image_token_positions),
        grid_rows=image.grid_rows,
        grid_cols=image.grid_cols,
        template_token_positions=shift(image.template_positions()),
    )
