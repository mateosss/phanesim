<!--
Copyright 2026, Yutong Wan.
SPDX-License-Identifier: BSD-3-Clause
-->

# Phanesim

Phanesim generates synthetic camera datasets in Blender, with an initial focus
on 2D hand-joint detection. It supports both a headless command-line workflow
for reproducible dataset generation and a Blender panel for interactive setup
and debugging.

## Features

- Renders with Blender EEVEE.
- Generates randomized hand, body, and head motion from Blender pose assets.
- Supports multiple cameras and configurable noise, distortion, vignette,
  field of view, camera rotation, and background motion.
- Writes images plus 2D/3D landmarks and hand bounding boxes.
- Describes sequences and motion in JSON validated by JSON Schema.
- Separates dataset planning from rendering, making long jobs resumable and
  straightforward to distribute with SLURM.

Future work may add visual-inertial SLAM, structure-from-motion, IMU, and lidar
data.

## Requirements and setup

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/)
- Blender, available on `PATH`, through `BLENDER_BIN`, or with `--blender`
- `wget`, only when downloading the optional full HDRI collection

```bash
uv sync --all-groups
uv run phanesim --help
```

One example environment map, `brown_photostudio_02_2k.exr`, is included in the
repository. Download the complete CC0 collection on demand from
[LRZ Sync+Share](https://syncandshare.lrz.de/getlink/fiDG43mJKsVSvcb7efxdEn/):

```bash
bash docs/download_hdris.sh
```

The collection contains 100 maps (about 1.2 GB). Existing files are skipped,
interrupted downloads can be resumed, and individual maps can be requested by
name:

```bash
bash docs/download_hdris.sh indoor_01_2k.exr day_01_2k.exr
```

Per-file authors, original source URLs, licenses, and SHA-256 checksums are
recorded in [`data/hdri/metadata.csv`](data/hdri/metadata.csv).

## Quick start

### Render one sequence

```bash
# Create a pose timeline.
uv run phanesim generate-motion --model data/models/model1/model1.blend \
    --output data/sequences/model1 --hand 4 --duration 1 --head

# Render the sequence that references that timeline.
uv run phanesim generate data/sequences/model1/sequence.json \
    --output output_folder
```

### Build a dataset

```bash
# Plan clips without rendering.
uv run phanesim plan-clips --template data/sequences/model1/sequence.json \
    --output dataset --clips 100 --frames 10 --hand 10

# Render the plan. Re-running resumes completed work.
uv run phanesim render-clips dataset

# Summarize hand visibility in the result.
uv run phanesim visibility dataset
```

| Command | Purpose |
|---|---|
| `generate-motion` | Create randomized pose-timeline JSON files. |
| `generate` | Render one sequence to frames and annotations. |
| `preview` | Bake a sequence into a `.blend` for inspection. |
| `plan-clips` | Plan a multi-clip dataset without rendering. |
| `render-clips` | Render a planned dataset; safe to resume. |
| `annotate` | Derive hand boxes and optional overlays from landmarks. |
| `visibility` | Report how many rendered frames show hands. |
| `validate` | Validate sequence or motion JSON against its schema. |

For complete options and behavior, see the **[CLI guide](docs/cli.md)** or run:

```bash
uv run phanesim COMMAND --help
```

## Documentation

- **[CLI guide](docs/cli.md):** commands, examples, output files, sequence
  configuration, dataset planning, and render resumption.
- **[Data specification](docs/data-specification.md):** the preliminary type
  and data model used by the project.
- **[Human generation pipeline](data/human_generation.md):** how the bundled
  bodies are derived, rigged, posed, and materialled.
- **[JSON schemas](src/phanesim/schemas):** machine-readable definitions for
  sequence and motion files.

## Blender workflow

The bundled `.blend` files run `bootstrap.py` at startup. It loads the project
scripts and adds the Phanesim panel at `View3D > Sidebar > Phanesim`. During
development, use the panel's `Reload Scripts` button to pick up Python changes
without reopening Blender. The panel is optional; dataset generation works
entirely through the CLI.

## Development

```bash
uv run pytest
uv run pyright
uv run ruff check .
uv run ruff format --check .
uv run reuse lint
```

The project uses uv for dependency management, Ruff for linting and formatting,
Pyright for type checking, pytest for tests, Git LFS for large assets, and
REUSE/SPDX metadata for licensing.

## Project conventions

- Use CSV with pandas and PyArrow for tabular data and JSON for configuration.
- Store timestamps as signed 64-bit nanoseconds.
- Write `T_a_b` for the transform from frame `b` to frame `a`, so
  `p_a = T_a_b * p_b`. The same subscripts apply to `R`, `q`, and `t`.
- Keep NumPy types at package boundaries and convert to Blender types only
  where Blender requires them.
- Prefer small, descriptive commits. Assisted commits use
  `Assisted-by: AGENT_NAME:MODEL_VERSION [TOOL1] [TOOL2]`.

## Third-party assets

The credits for bundled assets must be reproduced wherever the models or
rendered datasets are shared. They are also recorded in `REUSE.toml`.

### Accessory meshes embedded in `data/models/model1/model1.blend`

All three are licensed **CC-BY-4.0** (http://creativecommons.org/licenses/by/4.0/),
which requires the author to be credited. Commercial use is allowed.

> This work is based on "543 - Ring"
> (https://sketchfab.com/3d-models/543-ring-4c55eacf1f264799b5a61126678f8360)
> by Lizardsking (https://sketchfab.com/lizardsking)
> licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)

> This work is based on "Seiko Watch"
> (https://sketchfab.com/3d-models/seiko-watch-0796e23ab5c0448c9bdf3fe5c3b3e362)
> by carloshisserich (https://sketchfab.com/carloshisserich)
> licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)

> This work is based on "Braided Loop Wristband"
> (https://sketchfab.com/3d-models/braided-loop-wristband-d889ebab38da43fda673eb273945afdc)
> by Mikaeel Irani (https://sketchfab.com/mirani55)
> licensed under CC-BY-4.0 (http://creativecommons.org/licenses/by/4.0/)

### Body meshes

`model1` and `model2` are derived from MB-Lab base meshes
(Manuel Bastioni, MB-Lab contributors), rigged and posed for this project, and
carry **AGPL-3.0-only**. `model1.blend` is therefore a combined work under
`AGPL-3.0-only AND CC-BY-4.0`.

### Environment maps

The complete downloadable collection comes from
[Poly Haven](https://polyhaven.com/hdris) and
[ambientCG](https://ambientcg.com/list?type=HDRI), and
[Open HDRI](https://openhdri.org/). They are all **CC0-1.0** — public domain,
no attribution required. Each provides both the lighting and the background of
a render.

Only `brown_photostudio_02_2k.exr` is bundled with this repository; its author
is recorded in `REUSE.toml`. The other maps are hosted separately in the
[LRZ Sync+Share folder](https://syncandshare.lrz.de/getlink/fiDG43mJKsVSvcb7efxdEn/)
and are downloaded into the ignored `data/hdri/` directory when needed.
