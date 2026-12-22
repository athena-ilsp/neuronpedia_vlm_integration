"""Export xai_toolkit transcoders as a circuit-tracer transcoder set for the graph server.

Writes ``<cache>/local/<name>/{config.yaml, layer_N.safetensors}`` (serve with
``TRANSCODER_SET=local/<name>``), using the same bias folding as the SAELens conversion.
Top-k sets use ``activation: topk_relu``, from the athena-ilsp/circuit-tracer fork.

    uv run python circuit_tracer_export.py --run-dir /path/to/gemma-3-4b-it --name gemma-3-4b-it-xai-tc-topk64-16x
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file

import convert_xai_toolkit_to_saelens as conv


def default_cache_dir() -> Path:
    env = os.environ.get("CIRCUIT_TRACER_CACHE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "circuit_tracer"


def activation_config(ckpt: conv.Checkpoint) -> dict[str, Any]:
    if ckpt.config.get("batch_topk"):
        raise NotImplementedError(f"{ckpt.path}: BatchTopK uses a learned threshold, not a per-token top-k.")
    if ckpt.use_topk:
        return {"activation": "topk_relu", "k": int(ckpt.config["top_k"])}
    return {"activation": "relu"}


def block_hook(hook: str) -> str:
    """``blocks.7.mlp.hook_in`` -> ``mlp.hook_in``."""
    parts = hook.split(".", 2)
    if len(parts) != 3 or parts[0] != "blocks":
        raise ValueError(f"{hook!r} is not a block-level hook")
    return parts[2]


def circuit_tracer_state(ckpt: conv.Checkpoint) -> dict[str, torch.Tensor]:
    """The SAELens weights, with ``W_enc`` transposed to ``[d_sae, d_model]`` for ``F.linear``."""
    state = conv.saelens_state(ckpt)
    return {**state, "W_enc": state["W_enc"].T.contiguous()}


def circuit_tracer_forward(
    state: dict[str, torch.Tensor], activation: dict[str, Any], x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """circuit-tracer's encode, activation and decode on ``state``."""
    pre = F.linear(x, state["W_enc"], state["b_enc"])
    if activation["activation"] == "relu":
        acts = torch.relu(pre)
    else:
        _, indices = torch.topk(pre, k=activation["k"], dim=-1)
        acts = torch.relu(pre * torch.zeros_like(pre).scatter(-1, indices, 1.0))
    return acts, acts @ state["W_dec"] + state["b_dec"]


def check_export(ckpt: conv.Checkpoint, state: dict, activation: dict, n: int = 64) -> float:
    """Max abs difference from the xai_toolkit forward; raises if it is not a match."""
    d_in = state["W_enc"].shape[1]
    x = ckpt.tensors["b_centering"] + torch.randn(n, d_in, generator=torch.Generator().manual_seed(0)) * 2
    ref_acts, ref_out = conv.reference_forward(ckpt, x)
    acts, out = circuit_tracer_forward(state, activation, x)
    diff = max(float((acts - ref_acts).abs().max()), float((out - ref_out).abs().max()))
    if diff > 1e-3 * max(1.0, float(ref_out.abs().max())):
        raise ValueError(f"{ckpt.path}: export does not reproduce the xai_toolkit forward ({diff:.2e})")
    return diff


def export_run(run_dir: Path, layers: list[int], out_dir: Path, scan: str, checkpoint_step: str = "latest") -> None:
    """Write ``layers`` (every layer from 0, as circuit-tracer requires) as a transcoder set."""
    if layers != list(range(len(layers))):
        raise ValueError(f"circuit-tracer needs a transcoder for every layer from 0; got {layers}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    config: dict[str, Any] | None = None
    for layer in layers:
        ckpt = conv.read_checkpoint(conv.find_checkpoint(run_dir, layer, checkpoint_step))
        if not ckpt.is_transcoder:
            raise ValueError(f"{ckpt.path} is an SAE; attribution graphs need transcoders")
        layer_config = {
            "model_kind": "transcoder_set",
            "scan": scan,
            "feature_input_hook": block_hook(conv.neuronpedia_hook(ckpt.config["hook_point"], "in")[1]),
            "feature_output_hook": block_hook(conv.neuronpedia_hook(ckpt.config["out_hook_point"], "out")[1]),
            **activation_config(ckpt),
        }
        if config is not None and layer_config != config:
            raise ValueError(f"layer {layer} differs from layer 0 in hooks or activation: {layer_config} vs {config}")
        config = layer_config
        state = circuit_tracer_state(ckpt)
        diff = check_export(ckpt, state, layer_config)
        save_file(state, str(out_dir / f"layer_{layer}.safetensors"))
        print(f"layer {layer:>3} -> layer_{layer}.safetensors  max|diff| {diff:.1e}", flush=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="xai_toolkit run (holds layer_N/)")
    parser.add_argument("--name", required=True, help="set name; TRANSCODER_SET=local/<name>")
    parser.add_argument("--cache-dir", type=Path, help="circuit-tracer cache (default: its own)")
    args = parser.parse_args()
    ref = f"local/{args.name}"
    out_dir = (args.cache_dir or default_cache_dir()) / ref
    export_run(args.run_dir, conv.available_layers(args.run_dir), out_dir, scan=ref)
    print(f"\nWrote {out_dir}. Serve graphs with TRANSCODER_SET={ref}")


if __name__ == "__main__":
    main()
