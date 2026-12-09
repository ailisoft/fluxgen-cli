# Changelog

## Unreleased

- Fixed `fluxgen interactive` / `fluxgen repl` crashing on startup with
  `NameError: name 'InteractiveParser' is not defined`. The CLI package split moved
  `InteractiveParser` into `fluxgen.cli.interactive` without re-importing it into
  `fluxgen.cli`, so the REPL-only `get_parser(interactive=True)` path was broken and
  untested. Added regression tests for interactive parser construction, `ParserExit`
  handling, and REPL startup.
- Added `iris-3b` (Iris 3B Turbo) as a generation-only model: 3B pixel-space transformer
  (no VAE decode step) with a Qwen3 4B text encoder, fixed 4-step guidance-free schedule.
  `--steps` and step presets are accepted but have no effect (mflux replaces the schedule
  with the distilled one); `--negative-prompt` / `--init-image` are rejected up front
  (mflux hard-codes negative conditioning off for the Turbo schedule and the signature
  has no img2img params), while preset `guidance` values are silently ignored (MCP
  callers get guidance rejected instead). New `ModelSpec.min_pixels` floor: canvases
  below 442,368 pixels (e.g. the default `tiny` 512×512) are rejected up front with a
  clear error — Iris collapses into patch-grid artifacts there (verified same-seed:
  512×512 / 576×576 broken; 768×576, 960×544, 512×1024, 768×768, 1024×1024 clean).
  Prompts truncate at 300 tokens upstream. ~14 GB first-run download.
- Added `flux3-klein` (FLUX 3 Image Klein, 16-step guidance-free flow-map distilled) and
  `flux3-klein-edit` (same checkpoint, up to ten reference images) as generation and
  editing backends. The txt2img variant has no `negative_prompt` or img2img params
  upstream, so `--negative-prompt` and `--init-image` are rejected up front for
  `flux3-klein` with a clear error (new `ModelSpec.supports_init_image` flag; img2img
  kwargs are only forwarded when an init image is actually requested). ~19 GB first-run
  download.
- Bumped `mflux` floor to `>=0.24.0` (the `flux3` module landed upstream in 0.23.0;
  0.24.0 adds Iris-3B and the Pillow 13 security release) and raised the Python floor
  to 3.11 (mflux 0.24 drops 3.10).
- Added per-call `steps`, `guidance`, and `negative_prompt` parameters to the MCP
  `generate_image` tool. `steps` is capped by the existing `max_steps` setting and overrides
  the preset (lets agents run beyond preset step counts); `guidance` is bounded to `[1.0, 20]`
  and rejected for guidance-free models (turbo variants silently ignore CFG, so honoring it
  would mislead callers); values below 1.0 are rejected as well because most samplers skip
  CFG at `<= 1.0`; `negative_prompt` shares the prompt content filter and is rejected
  up front for models that would silently ignore it (Flux.2 Klein lacks the sampler input;
  the guidance-free turbo variants never encode a negative; models whose effective guidance
  is ≤ 1.0 skip negative encoding, so `guidance` > 1.0 is required alongside it) — an empty
  string is a valid explicit value, and a supplied `negative_prompt` is now recorded in the
  audit log like the prompt. The result dict reports the effective `steps`. Internals: step/guidance
  validation moved to shared `validation.resolve_steps`/`resolve_guidance` used by both
  tools; new `ModelSpec.supports_negative_prompt` flag.
- `qwen21` now defaults to 4-bit weights (`default_quantize=4` on the model spec). Quantization
  resolution is explicit `--quantize` → per-model default → preset → bf16; a model default
  overrides the preset value because presets encode choices made before the model existed,
  while the spec default encodes its memory profile (the ~17.5 GB bf16 text encoder is never
  quantized, so q4 keeps total peak around ~24 GB instead of ~46 GB). Wired through the CLI
  preload, the model-less `generate_image` path (MCP), and `ImageEditor.load`.
- Clarified `qwen21` edit status: upstream mflux 0.20.0 ships **txt2img only** — the
  `QwenImage21Edit` multi-reference/RGBA variant exists only on GitHub main and is unreleased,
  so editing remains on `flux2-klein-edit` (tracked in ROADMAP).
- Added `qwen21` (Qwen-Image-2.1) as a generation-only model: 7B single-stream block-causal
  DiT with a Qwen3-VL text encoder, 40-step guidance-free sampling (CFG 1.0). ~33 GB first-run
  download. Presets carrying `guidance` are ignored for this model (true CFG upstream needs a
  negative prompt, which fluxgen does not plumb).
- Bumped `mflux` floor to `>=0.20.0` (Qwen-Image-2.1 support landed upstream there; 0.19.x
  ships only the older Qwen-Image stack).
- Added `krea2` (Krea 2 Turbo) as a generation-only model: 8-step-distilled, CFG 1.0,
  ~33 GB first-run download (~32 GB+ unified memory recommended). Use `--steps 8 -q 8`;
  the shared presets (5/9/16 steps) predate its distillation and are not its sweet spot.
  Strength-based img2img works via `--init-image` (not Krea's hosted style-reference path).
- Bumped `mflux` floor to `>=0.19.1` (Krea 2 landed in 0.18.1; 0.19.1 adds security
  dependency floors).

## 0.4.0 - 2026-08-07

- Removed `qwen-image-edit` (Diffusers/GGUF/torch stack). Editing is mflux-only.
- Renamed edit model id from `flux2-klein` to `flux2-klein-edit` (no alias).
- Dropped unused deps: `torch`, `diffusers`, `transformers`, `accelerate`, `torchvision`, `gguf`.
- Consolidated model IDs / defaults / factories into `fluxgen/models.py`.
- Fixed guidance defaults: `Preset.guidance = None` no longer shadows per-model guidance.
- Removed Qwen-only `--true-cfg-scale` CLI flag.

## 0.3.3 - 2026-07-22

- Bumped `mflux` floor to `>=0.18.0` (FLUX.2-klein-9b-kv KV-cache speedup on multi-ref edits, `text_encoder_2` crash fix).
- Raised dep floors: `torch>=2.13.0`, `torchvision>=0.28.0`, `diffusers>=0.39.0`, `gguf>=0.19.0`, `pytest>=9.1.1`.
- Transitive bumps: `transformers`, `accelerate`, `safetensors`, `numpy`, `setuptools`, `pillow`.

## 0.3.2 - 2026-06-27

- Replaced `--timer` with `--no-timer` on `generate` and `edit`: timer is enabled by default, pass `--no-timer` to suppress it (opt-out pattern is more intuitive).
- Fixed `--resolution` flag priority: CLI now correctly overrides config file.
- Fixed partial `--width`/`--height` fallthrough: when only one dimension is passed, the
  other falls back to config value before the `tiny` default.
- Refactored `ModelManager` dispatch from else-fallback chain to explicit lookup table.
- Lazy-loaded `torch` import to speed up CLI startup.
- Removed redundant `StyleManager` dict copy and `ModelManager` cache lookup in hot path.
- Added resolution presets: `tiny`, `square`, `large`, `full` + aspect ratios `1:1`, `4:3`,
  `3:4`, `16:9`, `9:16`.

## 0.3.0 - 2026-05-16

- Removed `flux1-schnell` model from supported backends (deprecated).
- Split `flux2-klein` into `flux2-klein4b` (4B, default) and `flux2-klein9b` (9B). `flux2-klein` identifier removed.

## 0.2.0 - 2026-05-12

- Changed edit default output names to random Wonderwords filenames.
- Added Qwen-Image-Edit 2511 editing through Diffusers with GGUF transformer weights.
- Added `fluxgen edit image prompt` command for instruction-based image editing.
- Added accelerator-aware edit dtype handling: `bfloat16` on MPS/CUDA, `float32` on CPU.
- Added invalid edit output detection so NaN/blank black results fail instead of being saved.
- Added editor tests for pipeline wiring, defaults, dtype selection, and blank-output rejection.
- Refreshed README and added architecture documentation.
- Added `flux2-klein` (FLUX.2 Klein 9B) to supported models.

## 0.1.6

- Added initial `edit` command using Qwen-Image-Edit for instruction-based image editing.
- Refactored CLI to support subcommands with backward-compatible generation prompts.
- Added `fluxgen/editor.py` with MPS and CUDA device selection.
- Added dependencies: `torch`, `diffusers`, `transformers`, `accelerate`, `torchvision`, and `gguf`.

## 0.1.5

- Changed `--style` default to `none`.
- Added 8 built-in styles.
- Refactored `StyleManager`.

## 0.1.4

- Added `--timer` flag for generation timing.

## 0.1.3

- Added multi-model support through `--model`: `zimage-turbo`, `zimage`, and `flux1-schnell`.
