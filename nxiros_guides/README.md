# Adaptation guide for xai-toolkit VLM transcoders, with images as input

Branch `vlm-xai-toolkit-interp-engine` of athena-ilsp/neuronpedia_vlm_integration, compared with
upstream Neuronpedia `main`.

It serves the xai_toolkit transcoders from HF `ilsp/vlm-transcoders` for
Gemma-3-4B-IT and Qwen2.5-VL-3B. You can give an image to search, to feature pages and to
attribution graphs, and a graph shows which part of the image each node sits on.

For running it, see [STARTUP_STEPS.md](STARTUP_STEPS.md).

## The big picture

Neuronpedia's architecture stays the same; we convert the transcoders into the expected format and the
image handling sits in one new module per app.

```
              HF ilsp/vlm-transcoders (xai_toolkit checkpoints)
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                   │
           [1] make xai-import            [1] circuit_tracer_export.py
    download, convert, check, register   same weights, circuit-tracer layout
                    │                                   │
                    ▼                                   ▼
             SAELens folders                   circuit-tracer set
                    │                                   │
                    ▼                                   ▼
          [2] inference server                  [4] graph server
           image → processor →               vision part runs once,
         hooks on the text model           patches become input nodes
       (interp-engine fork, eager)          (circuit-tracer fork, HF)
                    │                                   │
                    └─────────────────┬─────────────────┘
                                      ▼
     [3, 4] webapp: image picker, patch heatmaps, image beside the graph
```

The numbers are the sections below.

## 0. Model-specific architectures

| | Gemma-3-4B-IT | Qwen2.5-VL-3B |
|---|---|---|
| Source set | `xai-tc-topk64-16x` | `xai-tc-topk128-16x` |
| Transcoders | top-64, 16× wide, read `blocks.L.mlp.hook_in` | top-128, 16× wide, same hook |
| Image tokens | 256, a fixed 16×16 grid | depends on the image size; capped at 448² pixels, i.e. about 256 |
| Search / feature pages | yes | yes |
| Attribution graphs | yes | not yet |

## 1. xai_toolkit → SAELens conversion

Code: `utils/neuronpedia-utils/neuronpedia_utils/xai_toolkit/`

Neuronpedia loads SAEs in SAELens format, so our xai_toolkit transcoders are converted to it once,
then served like any other SAE.

| Script | What it does |
|---|---|
| `convert_xai_toolkit_to_saelens.py` | Converts each layer to a SAELens folder (also checks it against the original xai_toolkit math). |
| `import_xai_release.py` | One model end to end: downloads the folder from `ilsp/vlm-transcoders`, converts it, adds it to the inference registry and writes the model's `.env.inference.*` config. |
| `circuit_tracer_export.py` | Writes the transcoders in circuit-tracer's format, for attribution graphs. |
| `apps/webapp/scripts/source-set.ts` | `make source-set-add`: registers the source set in the database; `STUBS=<n>` creates its feature pages, `GRAPH=1` enables it for graphs. |

One command per model, from the repo root. It registers the source set in the database and
creates an empty page for every feature:

```bash
make xai-import FOLDER=qwen2.5-vl-3b-instruct EXPORT_ROOT=../sae_weights/converted
```

The `Makefile` target runs `import_xai_release.py`, then `make source-set-add` (`source-set.ts`).

## 2. Image input in the inference server

Code: `apps/inference/neuronpedia_inference/`

Upstream Neuronpedia is text-only; we add a new module that handles images, and the existing endpoints call it. Text-only requests are unchanged.

| File | Change |
|---|---|
| `multimodal.py` (new) | Turns *(text, image)* into tokens plus `pixel_values`: the image goes into one chat turn, placed by the model's own processor, so it works model agnostically. Also gives the image's token positions and patch grid. |
| `engine_adapter.py` | Passes `pixel_values` to the model through interp-engine's `forward_kwargs` (added in our fork). |
| `endpoints/activation/all.py`, `single.py` | Search and a feature page's test box accept `imageBase64` and return an `image` block (token positions + grid). `ignoreChatTemplateTokens` hides the chat template's tokens from the ranking. |
| `schemas/activation.py` | The new request and response fields. |
| `endpoints/capabilities.py` | Reports `image_input`, so the webapp shows the image picker only where it works. |
| `config.py`, `saes/saelens.py` | Serve our converted transcoders from local disk (`extra_saes.local.yaml`, gitignored). |
| `memory_cost.py`, `server.py` | Small: memory costing for image requests; `ALLOW_CUDA_MINOR_MISMATCH` for borges' CUDA driver. |

Images need the eager (HF) backend, so both model configs set `FORCE_BACKEND=eager`.

## 3. Search and feature pages in the webapp

Code: `apps/webapp/`

The existing search box and a feature page's test box gain an image picker. The image's 256 patch tokens show as one `[image]` token in the text, plus a heatmap over the image. The changes are in two places: the UI, and the webapp API routes that pass the image to the inference server.

**UI**

| File | Change |
|---|---|
| `lib/utils/image-prompt.ts` (new) | Helpers that collapse the image's patch tokens into one `[image]` token and place patches on the grid (unit-tested). |
| `components/inference-searcher/image-input.tsx`, `image-patch-grid.tsx` (new) | The image picker, and the image with its patch grid as a heatmap or a patch selector. |
| `components/inference-searcher/inference-searcher.tsx`, `result-item.tsx` | Search: send the image, sort by a patch or the whole image, show each feature's heatmap. |
| `components/activation-single-form.tsx` | Feature page test box: the same, for one feature. |

**Webapp API (server side)**

| File | Change |
|---|---|
| `app/api/search-all/route.tsx`, `app/api/activation/new/route.tsx`, `lib/utils/inference.ts` | Pass `imageBase64` to the inference server. Image searches aren't cached or saved, since the image isn't stored. |
| `app/api/model/image-input/route.ts` (new) | Asks the inference server whether it takes images; the picker appears only then. |

## 4. Attribution graphs with an image

Code: `apps/graph/`, `apps/webapp/app/[modelId]/graph/`, and the circuit-tracer fork.

The graph's generate dialog takes an image. The graph server traces through the image's patch
positions, so each patch is an input node, and the graph view shows the image beside the graph,
highlighting the patch of the hovered node. Gemma-3-4B-IT only for now; a graph takes ~4–5 min.

**circuit-tracer fork** (athena-ilsp/circuit-tracer)

| Change | What it does |
|---|---|
| `multimodal_inputs(forward_kwargs)` | Runs the vision part once per prompt, then replays its output into the text model on every attribution pass. Patch features become the graph's input nodes. |
| `topk_relu` activation | Runs our top-k transcoders correctly; before, a top-k set loaded from circuit-tracer's cache silently fell back to plain ReLU. |

**Graph server** (`apps/graph/neuronpedia_graph/`)

| File | Change |
|---|---|
| `image_prompt.py` (new) | Puts the image where the model's chat template puts one, runs the processor, and describes the patch grid for the UI. |
| `server.py`, `schemas.py` | `/generate-graph` and `/forward-pass` accept `image_base64`; the graph JSON gets `metadata.image_input`. Image graphs are capped (batch 2, 500 feature nodes) to fit memory and the webapp's 5-minute limit. |
| `circuit_tracer_graph.py`, `runtime_env.py` | Pass the image inputs to circuit-tracer; `OFFLOAD=cpu` to fit a 24 GB GPU. |

**UI** (`apps/webapp/app/[modelId]/graph/`)

| File | Change |
|---|---|
| `generate-graph-modal.tsx` | Image picker; the token preview shows the image as one chip. |
| `image-patch-view.tsx` (new), `wrapper.tsx` | The image left of the graph, with the hovered node's patch in green. |
| `link-graph.tsx` | Empty patch columns collapse; the rest are labelled `▦row,col`. |
| `graph-toolbar.tsx`, `graph-info-modal.tsx`, `page.tsx`, `components/provider/graph-provider.tsx` | Prompts show the image as one chip; locally, graphs made signed out appear under "My graphs". |

**Webapp API and storage**

| File | Change |
|---|---|
| `app/api/graph/generate/route.ts`, `tokenize/route.ts`, `lib/utils/graph.ts` | Pass `imageBase64` to the graph server. |
| `lib/utils/s3.ts`, `app/api/graph/signed-put/route.ts`, `next.config.js`, `lib/env.ts` | Store graphs in a local MinIO (`AWS_ENDPOINT_URL`) and serve them through the webapp's `/graph-storage` path. |

Our transcoders reach circuit-tracer through `circuit_tracer_export.py` (part 1).

## 5. Two library forks

| Fork (athena-ilsp) | Branch | Change | Used by |
|---|---|---|---|
| `interp-engine` | `vlm-xai-toolkit-interp-engine` | `forward_kwargs` on capture, eager only (vLLM refuses it); on v1.14.3, commit `ae5cf12` | inference |
| `circuit-tracer` | `vlm-xai-toolkit-circuit-tracer` | `topk_relu` (`70a2ab3`) and `multimodal_inputs` (`9bc944c`) | graph |

Each app's `pyproject.toml` pins its fork as a git dependency at a commit hash
(`[tool.uv.sources]`), so anyone who clones the branch gets the same code.

## Limitations and TODOs

- **Graphs are Gemma only.** The graph code is model-agnostic, but Qwen needs its circuit-tracer
  export and a test.
- **Images need the eager backend.** vLLM would need the engine fork patched.
- **GPU sharing:** on one 24 GB card, Gemma inference and the graph server can't run together.
- **Not done yet:**
  - image DFA;
  - dashboards and auto-interp explanations for these features (the pages exist but are empty);
  - an admin-page importer for the HF release.
- The webapp runs in dev mode, so first page loads are slow.
