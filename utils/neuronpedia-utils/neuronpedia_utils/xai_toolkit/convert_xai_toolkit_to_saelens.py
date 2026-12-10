"""Convert xai_toolkit SAE / transcoder checkpoints into SAELens folders for Neuronpedia inference.

Reads ``layer_N/checkpoint_step_K/sae_model/`` (training runs) or ``layer_N/`` (released sets).
Biases are folded exactly and each layer is checked against the xai_toolkit forward:

    b_enc' = b_enc - b_centering @ W_enc
    b_dec' = b_dec + b_centering (SAE) | b_dec_out (transcoder)
    top-k reconstruction_scale is folded into W_dec and b_dec'

A top-k transcoder with d_in == d_out is saved as a TopKSAE (same math; SAELens has no top-k
transcoder), with its output hook kept as ``hook_name_out``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from sae_lens.saes.sae import SAE, SAEMetadata
from sae_lens.saes.standard_sae import StandardSAE, StandardSAEConfig
from sae_lens.saes.topk_sae import TopKSAE, TopKSAEConfig
from sae_lens.saes.transcoder import Transcoder, TranscoderConfig
from safetensors.torch import load_file

CONFIG_NAME = "config.json"
WEIGHTS_SAFE_NAME = "model.safetensors"
WEIGHTS_PT_NAME = "pytorch_model.bin"

# (module, side) -> Neuronpedia hook. "in" is xai_toolkit's hook_point, "out" its out_hook_point.
# On Gemma, the raw MLP output (mlp.hook_out) and the post-norm one (hook_mlp_out) differ.
HOOK_TABLE: dict[tuple[str, str], str] = {
    ("mlp", "in"): "blocks.{layer}.mlp.hook_in",
    ("pre_feedforward_layernorm", "out"): "blocks.{layer}.mlp.hook_in",
    ("mlp", "out"): "blocks.{layer}.mlp.hook_out",
    ("post_feedforward_layernorm", "in"): "blocks.{layer}.mlp.hook_out",
    ("post_feedforward_layernorm", "out"): "blocks.{layer}.hook_mlp_out",
}

_LAYER_MODULE = re.compile(r"(?:^|\.)layers\.(\d+)\.(\w+)$")


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    config: dict[str, Any]
    tensors: dict[str, torch.Tensor]

    @property
    def is_transcoder(self) -> bool:
        return "b_dec_out" in self.tensors

    @property
    def use_topk(self) -> bool:
        return bool(self.config.get("use_topk"))


def find_checkpoint(run_dir: Path, layer: int, step: str) -> Path:
    """The folder holding ``config.json`` for ``layer``."""
    layer_dir = run_dir / f"layer_{layer}"
    if (layer_dir / CONFIG_NAME).exists():
        if step != "latest":
            raise ValueError(f"{layer_dir} is a flattened release with one checkpoint; omit --checkpoint-step")
        return layer_dir
    steps = sorted(
        (d for d in layer_dir.glob("checkpoint_step_*") if d.is_dir()),
        key=lambda d: int(d.name.removeprefix("checkpoint_step_")),
    )
    if not steps:
        raise FileNotFoundError(f"no checkpoint_step_* under {layer_dir}")
    chosen = steps[-1] if step == "latest" else layer_dir / f"checkpoint_step_{step}"
    model_dir = chosen / "sae_model"
    if not (model_dir / CONFIG_NAME).exists():
        raise FileNotFoundError(f"{model_dir / CONFIG_NAME} not found")
    return model_dir


def available_layers(run_dir: Path) -> list[int]:
    return sorted(int(d.name.removeprefix("layer_")) for d in run_dir.glob("layer_*") if d.is_dir())


def read_checkpoint(model_dir: Path) -> Checkpoint:
    config = json.loads((model_dir / CONFIG_NAME).read_text())
    if (model_dir / WEIGHTS_SAFE_NAME).exists():
        tensors = load_file(str(model_dir / WEIGHTS_SAFE_NAME), device="cpu")
    elif (model_dir / WEIGHTS_PT_NAME).exists():
        tensors = torch.load(model_dir / WEIGHTS_PT_NAME, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"no {WEIGHTS_SAFE_NAME} or {WEIGHTS_PT_NAME} in {model_dir}")
    return Checkpoint(path=model_dir, config=config, tensors={k: v.float() for k, v in tensors.items()})


def neuronpedia_hook(toolkit_hook: str, side: str) -> tuple[int, str]:
    """``(layer, Neuronpedia hook)`` for an xai_toolkit hook point on the ``in``/``out`` side of its module."""
    match = _LAYER_MODULE.search(toolkit_hook.rsplit(".hook_", 1)[0])
    if match is None:
        raise ValueError(f"{toolkit_hook!r} does not name a module inside a decoder layer (`...layers.N.<module>`)")
    layer, module = int(match.group(1)), match.group(2)
    template = HOOK_TABLE.get((module, side))
    if template is None:
        raise ValueError(
            f"No Neuronpedia hook for the {side}put of `{module}` ({toolkit_hook!r}). "
            "Pass --hook-name / --hook-name-out with a {layer} placeholder, or extend HOOK_TABLE."
        )
    return layer, template.format(layer=layer)


def reference_forward(ckpt: Checkpoint, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """xai_toolkit's forward from the raw tensors: ``(acts, output)``."""
    t = ckpt.tensors
    acts = torch.relu((x - t["b_centering"]) @ t["W_enc"] + t["b_enc"])
    if ckpt.use_topk:
        values, indices = acts.topk(int(ckpt.config["top_k"]), dim=-1)
        acts = torch.zeros_like(acts).scatter(-1, indices, values)
    if ckpt.is_transcoder:
        out = acts @ t["W_dec"] + t["b_dec_out"]
    else:
        out = acts @ t["W_dec"] + t["b_dec"] + t["b_centering"]
    if ckpt.use_topk and "reconstruction_scale" in t:
        out = out * t["reconstruction_scale"]
    return acts, out


def saelens_state(ckpt: Checkpoint) -> dict[str, torch.Tensor]:
    """SAELens weights that reproduce ``reference_forward`` (see the module docstring)."""
    t = ckpt.tensors
    scale = t["reconstruction_scale"] if ckpt.use_topk and "reconstruction_scale" in t else torch.ones(1)
    out_bias = t["b_dec_out"] if ckpt.is_transcoder else t["b_dec"] + t["b_centering"]
    return {
        "W_enc": t["W_enc"].contiguous(),
        "b_enc": (t["b_enc"] - t["b_centering"] @ t["W_enc"]).contiguous(),
        "W_dec": (t["W_dec"] * scale).contiguous(),
        "b_dec": (out_bias * scale).contiguous(),
    }


def build_saelens(ckpt: Checkpoint, metadata: dict[str, Any]) -> SAE[Any]:
    d_in, d_sae = ckpt.tensors["W_enc"].shape
    d_out = ckpt.tensors["W_dec"].shape[1]
    if ckpt.config.get("batch_topk"):
        raise NotImplementedError(f"{ckpt.path}: BatchTopK uses a learned threshold, which no SAELens class models.")
    if ckpt.is_transcoder and ckpt.use_topk and d_in != d_out:
        raise NotImplementedError(
            f"{ckpt.path}: a top-k transcoder with d_in != d_out ({d_in} -> {d_out}) has no SAELens class."
        )
    common: dict[str, Any] = {
        "d_in": d_in,
        "d_sae": d_sae,
        "dtype": "float32",
        "device": "cpu",
        "apply_b_dec_to_input": False,
        "metadata": SAEMetadata(**metadata),
    }
    sae: SAE[Any]
    if ckpt.is_transcoder and not ckpt.use_topk:
        sae = Transcoder(TranscoderConfig(**common, d_out=d_out))
    elif ckpt.use_topk:
        # Decoder rows are unit norm, so no rescaling; keeps the trained top-k selection.
        sae = TopKSAE(TopKSAEConfig(**common, k=int(ckpt.config["top_k"]), rescale_acts_by_decoder_norm=False))
    else:
        sae = StandardSAE(StandardSAEConfig(**common))
    sae.load_state_dict(saelens_state(ckpt))
    return sae


def check_conversion(sae: SAE[Any], ckpt: Checkpoint, n: int = 64) -> dict[str, float]:
    """Max abs difference from the xai_toolkit forward; raises if it is not a match."""
    x = ckpt.tensors["b_centering"] + torch.randn(n, sae.cfg.d_in, generator=torch.Generator().manual_seed(0)) * 2
    ref_acts, ref_out = reference_forward(ckpt, x)
    with torch.no_grad():
        acts = sae.encode(x)
        out = sae.decode(acts)
    diffs = {"acts": float((acts - ref_acts).abs().max()), "output": float((out - ref_out).abs().max())}
    if max(diffs.values()) > 1e-3 * max(1.0, float(ref_out.abs().max())):
        raise ValueError(f"{ckpt.path}: conversion does not reproduce the xai_toolkit forward: {diffs}")
    return diffs


def convert_layer(
    ckpt: Checkpoint,
    out_dir: Path,
    *,
    np_model_id: str,
    np_set_name: str,
    hf_model_id: str,
    hook_name: str | None = None,
    hook_name_out: str | None = None,
) -> tuple[str, dict[str, float]]:
    """Write one checkpoint as a SAELens folder; return its folder name and the check's diffs."""
    cfg = ckpt.config
    layer, auto_in = neuronpedia_hook(cfg["hook_point"], "in")
    metadata: dict[str, Any] = {
        "model_name": hf_model_id,
        "hook_name": hook_name.format(layer=layer) if hook_name else auto_in,
        "hook_head_index": None,
        "prepend_bos": True,
        "context_size": int(cfg.get("context_size", 128)),
        "neuronpedia_id": f"{np_model_id}/{layer}-{np_set_name}",
        "model_from_pretrained_kwargs": {},
        "xai_toolkit_hook_point": cfg["hook_point"],
        "xai_toolkit_checkpoint": str(ckpt.path),
    }
    if ckpt.is_transcoder:
        out_hook = cfg.get("out_hook_point")
        if not out_hook and not hook_name_out:
            raise ValueError(f"{ckpt.path}: transcoder config has no out_hook_point; pass --hook-name-out")
        metadata["hook_name_out"] = (
            hook_name_out.format(layer=layer) if hook_name_out else neuronpedia_hook(out_hook, "out")[1]
        )
        metadata["xai_toolkit_out_hook_point"] = out_hook
    sae = build_saelens(ckpt, metadata)
    diffs = check_conversion(sae, ckpt)
    folder = f"layer_{layer}"
    sae.save_model(str(out_dir / folder))
    return folder, diffs


def convert_run(
    run_dir: Path,
    layers: list[int],
    out_dir: Path,
    *,
    np_model_id: str,
    np_set_name: str,
    hf_model_id: str,
    checkpoint_step: str = "latest",
    hook_name: str | None = None,
    hook_name_out: str | None = None,
) -> None:
    """Convert ``layers`` of a run into ``out_dir`` (replaced)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for layer in layers:
        ckpt = read_checkpoint(find_checkpoint(run_dir, layer, checkpoint_step))
        folder, diffs = convert_layer(
            ckpt,
            out_dir,
            np_model_id=np_model_id,
            np_set_name=np_set_name,
            hf_model_id=hf_model_id,
            hook_name=hook_name,
            hook_name_out=hook_name_out,
        )
        kind = "transcoder" if ckpt.is_transcoder else "topk SAE" if ckpt.use_topk else "SAE"
        print(
            f"layer {layer:>3} -> {folder} ({kind}) max|diff| acts={diffs['acts']:.1e} out={diffs['output']:.1e}",
            flush=True,
        )


def registry_entry(release: str, hf_model_id: str, np_model_id: str, np_set_name: str, layers: list[int]) -> dict:
    """The ``extra_saes.yaml`` entry; ``release`` is an HF repo or a local export path."""
    return {
        release: {
            "model": hf_model_id,
            "saes": [
                {"path": f"layer_{layer}", "neuronpedia": f"{np_model_id}/{layer}-{np_set_name}"} for layer in layers
            ],
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="xai_toolkit run directory (holds layer_N/)")
    parser.add_argument("--checkpoint-step", default="latest", help="'latest' or a step number")
    parser.add_argument("--layers", default="all", help="'all' or comma-separated layer numbers")
    parser.add_argument("--np-model-id", required=True, help="e.g. gemma-3-4b-it")
    parser.add_argument("--hf-model-id", required=True, help="e.g. google/gemma-3-4b-it")
    parser.add_argument("--np-set-name", required=True, help="e.g. xai-tc-topk64-16x")
    parser.add_argument("--upload-repo", help="HF repo to upload to; without it the registry points at --out-dir")
    parser.add_argument("--hook-name", help="override the input hook, with a {layer} placeholder")
    parser.add_argument("--hook-name-out", help="override a transcoder's output hook, with a {layer} placeholder")
    parser.add_argument("--out-dir", type=Path, help="default: exports/<upload repo name>")
    parser.add_argument("--upload", action="store_true", help="upload the export to --upload-repo (private)")
    args = parser.parse_args()
    if not args.upload_repo and not args.out_dir:
        parser.error("pass --upload-repo, --out-dir, or both")
    if args.upload and not args.upload_repo:
        parser.error("--upload needs --upload-repo")

    layers = available_layers(args.run_dir) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    out_dir = (args.out_dir or Path("exports") / args.upload_repo.split("/")[-1]).resolve()
    convert_run(
        args.run_dir,
        layers,
        out_dir,
        np_model_id=args.np_model_id,
        np_set_name=args.np_set_name,
        hf_model_id=args.hf_model_id,
        checkpoint_step=args.checkpoint_step,
        hook_name=args.hook_name,
        hook_name_out=args.hook_name_out,
    )

    entry = registry_entry(
        args.upload_repo or str(out_dir), args.hf_model_id, args.np_model_id, args.np_set_name, layers
    )
    registry_path = out_dir.parent / f"{out_dir.name}.registry.yaml"
    registry_path.write_text(yaml.safe_dump(entry, sort_keys=False))
    print(f"\nRegistry entry for extra_saes.yaml: {registry_path}")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.upload_repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out_dir), repo_id=args.upload_repo)
        print(f"Uploaded to https://huggingface.co/{args.upload_repo}")


if __name__ == "__main__":
    main()
