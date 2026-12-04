# demoparser2-smoke-parsing

A smoke-voxel-capable build of [LaihoE/demoparser](https://github.com/LaihoE/demoparser),
based on upstream tag `v0.41.4` (commit
`db3ba5f7a1b02b8cb27d0063d52649883a98469c`).

The Python distribution name and import name are both
`demoparser2_smoke_parsing`. Python import identifiers cannot contain hyphens,
so the hyphenated spelling `demoparser2-smoke-parsing` is only accepted by pip
(pip treats `-` and `_` as equivalent).

```python
from demoparser2_smoke_parsing import DemoParser
```

## Repository scope

This fork keeps only the Python binding:

- kept: `src/parser` (Rust parser core), `src/csgoproto`, `src/python` (pyo3
  binding and package metadata), Python examples and Python documentation;
- removed: `src/node` (Node.js/NAPI binding and npm packages), `src/wasm`
  (WebAssembly binding), `documentation/js`, `examples/WASM`, and the
  JavaScript `index.js` copies of the examples.

The removed components are not needed to build or use the Python wheel.
`maturin build --manifest-path src/python/Cargo.toml` only depends on
`src/python`, `src/parser` and `src/csgoproto`.

## What is added

Compared with upstream `v0.41.4`:

- `DemoParser.decode_smoke_voxel_journal(...)` decodes CS2 smoke voxel
  journals into occupied 32x32x32 voxel grids.
- Smoke model: 20 world units per cell,
  `world = detonation + (grid - 15.5) * 20`; the per-cell `u64` mask is a
  rejection bitmap (1 = map geometry, 0 = free); the cloud is the active seeds
  plus a four-step six-connected flood fill through free sub-cells.
- `write_replay_parquet`, `read_replay_parquet_round`,
  `read_replay_parquet_round_binary`.
- `parse_ticks`.
- Utility/inferno collection additions from the same patch series.

This repository intentionally does **not** include the separate CPU-parser,
fixed8, or sticker-attribute overlays. It is the upstream parser plus the
smoke/Parquet patch.

## Install

Build a wheel and install it:

```bash
pip install --no-deps dist/demoparser2_smoke_parsing-0.41.4-*.whl
```

The distribution and import names also differ from upstream `demoparser2`, so
both packages can be installed side by side. To replace a previously installed
build of this fork:

```bash
pip uninstall -y demoparser2_smoke_parsing
pip install --no-deps dist/demoparser2_smoke_parsing-0.41.4-*.whl
```

## Build

Prerequisites: Rust stable, Python 3.8+, and `maturin==1.14.1`. Using `uv`
avoids a global maturin install.

### Windows

```powershell
uv run --no-project --with maturin==1.14.1 maturin build `
  --release --locked `
  --manifest-path src\python\Cargo.toml `
  --interpreter E:\miniconda\envs\cs\python.exe `
  --out dist
```

### macOS / Linux

```bash
uv run --no-project --with maturin==1.14.1 maturin build \
  --release --locked \
  --manifest-path src/python/Cargo.toml \
  --interpreter "$(command -v python3)" \
  --out dist
```

The wheel tag follows the build interpreter/platform (for example
`cp311-cp311-win_amd64`, `cp311-cp311-macosx_11_0_arm64`).

The upstream 58 MB `src/parser/test_demo.dem` test asset is not committed to
this repository. It is not needed to build the extension; fetch it from
upstream if you want to run upstream's e2e tests.

## API example

```python
from demoparser2_smoke_parsing import DemoParser

parser = DemoParser("demo.dem")
rows = parser.parse_grenades(
    extra=[
        "m_VoxelFrameData",
        "m_nVoxelFrameDataSize",
        "m_nVoxelUpdate",
        "m_vSmokeDetonationPos",
        "m_bDidSmokeEffect",
    ]
)

for row in rows:
    if row["grenade_type"] != "CSmokeGrenadeProjectile":
        continue
    if not row["m_bDidSmokeEffect"]:
        continue
    decoded = DemoParser.decode_smoke_voxel_journal(
        bytes(row["m_VoxelFrameData"]),
        int(row["m_nVoxelFrameDataSize"]),
        list(row["m_vSmokeDetonationPos"]),
        None,
    )
    # decoded[-1]["voxel_count"], decoded[-1]["cells"]
```

## Verification

On the reference demo at tick 3700, the Rust decoder matches the Python
reference decoder sample-for-sample with zero mismatches:

| entity | samples | mismatches | final voxels |
|---|---|---|---|
| 126 | 22 | 0 | 908 |
| 265 | 15 | 0 | 954 |
| 297 | 15 | 0 | 905 |
| 304 | 15 | 0 | 557 |

## License and attribution

This project is derived from
[LaihoE/demoparser](https://github.com/LaihoE/demoparser), which is distributed
under the MIT License. The upstream `LICENSE` file is kept in this repository.
The smoke/Parquet changes are additional modifications on top of upstream
`v0.41.4`.

If you redistribute a wheel built from this repository, keep the upstream MIT
notice and credit LaihoE/demoparser.
