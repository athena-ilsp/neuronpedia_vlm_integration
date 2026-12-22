"""Conversion, circuit-tracer export and import helpers, on small synthetic checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml
from sae_lens.saes.sae import SAE
from safetensors.torch import save_file

import circuit_tracer_export as cte
import convert_xai_toolkit_to_saelens as conv
import import_xai_release as imp

D_IN, D_SAE = 16, 64
PREFIX = "model.language_model.layers"


def write_checkpoint(
    run_dir: Path,
    layer: int,
    *,
    transcoder: bool,
    topk: int | None = None,
    step: int = 1000,
    flat: bool = False,
    **extra_config,
) -> Path:
    g = torch.Generator().manual_seed(layer + step)
    W_dec = torch.randn(D_SAE, D_IN, generator=g)
    tensors = {
        "W_enc": torch.randn(D_IN, D_SAE, generator=g) * 0.3,
        "b_enc": torch.randn(D_SAE, generator=g) * 0.1,
        "W_dec": W_dec / W_dec.norm(dim=1, keepdim=True),
        "b_dec": torch.randn(D_IN, generator=g) * 0.1,
        "b_centering": torch.randn(D_IN, generator=g),
    }
    if transcoder:
        tensors["b_dec_out"] = torch.randn(D_IN, generator=g) * 0.1
    if topk:
        tensors["reconstruction_scale"] = torch.tensor([1.7])
    module_in = "mlp.hook_in" if transcoder else "post_feedforward_layernorm.hook_in"
    config = {
        "hook_point": f"{PREFIX}.{layer}.{module_in}",
        "out_hook_point": f"{PREFIX}.{layer}.mlp.hook_out" if transcoder else None,
        "use_topk": topk is not None,
        "top_k": topk,
        "expansion_factor": D_SAE // D_IN,
        **extra_config,
    }
    model_dir = run_dir / f"layer_{layer}"
    if not flat:
        model_dir = model_dir / f"checkpoint_step_{step}" / "sae_model"
    model_dir.mkdir(parents=True)
    (model_dir / conv.CONFIG_NAME).write_text(json.dumps(config))
    save_file(tensors, str(model_dir / conv.WEIGHTS_SAFE_NAME))
    return model_dir


def convert(tmp_path: Path, model_dir: Path) -> tuple[conv.Checkpoint, SAE]:
    ckpt = conv.read_checkpoint(model_dir)
    folder, _ = conv.convert_layer(
        ckpt, tmp_path / "out", np_model_id="gemma-3-4b-it", np_set_name="xai-test", hf_model_id="google/gemma-3-4b-it"
    )
    return ckpt, SAE.load_from_disk(str(tmp_path / "out" / folder), device="cpu")


def sample(ckpt: conv.Checkpoint) -> torch.Tensor:
    return ckpt.tensors["b_centering"] + torch.randn(32, D_IN, generator=torch.Generator().manual_seed(1)) * 2


# --- SAELens conversion ---


@pytest.mark.parametrize(("transcoder", "topk"), [(False, None), (True, None), (False, 8), (True, 8)])
def test_saved_and_reloaded_model_matches_xai_toolkit(tmp_path: Path, transcoder: bool, topk: int | None):
    ckpt, sae = convert(tmp_path, write_checkpoint(tmp_path / "run", 3, transcoder=transcoder, topk=topk))
    x = sample(ckpt)
    ref_acts, ref_out = conv.reference_forward(ckpt, x)
    with torch.no_grad():
        acts = sae.encode(x)
        torch.testing.assert_close(acts, ref_acts, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(sae.decode(acts), ref_out, atol=1e-4, rtol=1e-4)


def test_metadata_has_neuronpedia_hooks_and_id(tmp_path: Path):
    _, sae = convert(tmp_path, write_checkpoint(tmp_path / "run", 5, transcoder=True, topk=8))
    assert sae.cfg.metadata.hook_name == "blocks.5.mlp.hook_in"
    assert sae.cfg.metadata.hook_name_out == "blocks.5.mlp.hook_out"
    assert sae.cfg.metadata.neuronpedia_id == "gemma-3-4b-it/5-xai-test"


@pytest.mark.parametrize(
    ("hook", "side", "expected"),
    [
        (f"{PREFIX}.7.mlp.hook_in", "in", "blocks.7.mlp.hook_in"),
        (f"{PREFIX}.7.pre_feedforward_layernorm.hook_out", "out", "blocks.7.mlp.hook_in"),
        (f"{PREFIX}.7.post_feedforward_layernorm.hook_in", "in", "blocks.7.mlp.hook_out"),  # raw MLP output
        (f"{PREFIX}.7.post_feedforward_layernorm.hook_out", "out", "blocks.7.hook_mlp_out"),
    ],
)
def test_hook_mapping(hook: str, side: str, expected: str):
    assert conv.neuronpedia_hook(hook, side) == (7, expected)


def test_unmapped_hook_is_refused():
    with pytest.raises(ValueError, match="--hook-name"):
        conv.neuronpedia_hook(f"{PREFIX}.3.post_attention_layernorm.hook_out", "out")


def test_batch_topk_is_refused(tmp_path: Path):
    ckpt = conv.read_checkpoint(write_checkpoint(tmp_path / "run", 1, transcoder=True, topk=8, batch_topk=True))
    with pytest.raises(NotImplementedError, match="BatchTopK"):
        conv.build_saelens(ckpt, {"hook_name": "blocks.1.mlp.hook_in"})


def test_checkpoint_layouts(tmp_path: Path):
    flat = write_checkpoint(tmp_path / "release", 6, transcoder=True, flat=True)
    assert conv.find_checkpoint(tmp_path / "release", 6, "latest") == flat
    write_checkpoint(tmp_path / "run", 0, transcoder=False, step=900)
    newest = write_checkpoint(tmp_path / "run", 0, transcoder=False, step=10000)
    assert conv.find_checkpoint(tmp_path / "run", 0, "latest") == newest  # numeric, not lexical


# --- circuit-tracer export ---


def test_circuit_tracer_export(tmp_path: Path):
    run = tmp_path / "run"
    for layer in range(2):
        write_checkpoint(run, layer, transcoder=True, topk=8, flat=True)
    out = tmp_path / "local" / "x"
    cte.export_run(run, [0, 1], out, scan="local/x")

    config = yaml.safe_load((out / "config.yaml").read_text())
    assert config["feature_input_hook"] == "mlp.hook_in"
    assert config["feature_output_hook"] == "mlp.hook_out"
    assert (config["activation"], config["k"]) == ("topk_relu", 8)

    ckpt = conv.read_checkpoint(conv.find_checkpoint(run, 0, "latest"))
    x = sample(ckpt)
    ref_acts, ref_out = conv.reference_forward(ckpt, x)
    acts, out_ = cte.circuit_tracer_forward(cte.circuit_tracer_state(ckpt), config, x)
    torch.testing.assert_close(acts, ref_acts, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_, ref_out, atol=1e-4, rtol=1e-4)


def test_circuit_tracer_export_needs_every_layer(tmp_path: Path):
    with pytest.raises(ValueError, match="every layer from 0"):
        cte.export_run(tmp_path, [0, 2], tmp_path / "out", scan="local/x")


# --- import helpers ---


def test_names():
    assert imp.default_model_id("qwen2.5-vl-3b-instruct/") == "qwen2.5-vl-3b-it"
    assert imp.set_name_for({"use_topk": True, "top_k": 64, "expansion_factor": 16}, True) == "xai-tc-topk64-16x"
    assert imp.set_name_for({"use_topk": False, "expansion_factor": 8}, False) == "xai-sae-l1-8x"


def test_merge_registry_replaces_the_same_set_only(tmp_path: Path):
    path = tmp_path / "extra_saes.local.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "/old": {"model": "m", "saes": [{"path": "layer_0", "neuronpedia": "gemma-3-4b-it/0-xai-tc"}]},
                "/other": {"model": "m", "saes": [{"path": "layer_0", "neuronpedia": "gemma-3-4b-it/0-other"}]},
            }
        )
    )
    new = {"/new": {"model": "m", "saes": [{"path": "layer_0", "neuronpedia": "gemma-3-4b-it/0-xai-tc"}]}}
    imp.merge_registry(new, "gemma-3-4b-it", "xai-tc", path)
    assert set(yaml.safe_load(path.read_text())) == {"/other", "/new"}
