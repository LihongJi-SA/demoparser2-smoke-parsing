# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A Python-binding-only fork of [LaihoE/demoparser](https://github.com/LaihoE/demoparser) at upstream `v0.41.4`, plus a smoke-voxel/Parquet patch. Distribution name and Python import name are both `demoparser2_smoke_parsing` (hyphens are invalid in imports; pip also accepts `demoparser2-smoke-parsing`).

Removed relative to upstream: `src/node`, `src/wasm`, JS examples and docs. Only `src/parser`, `src/csgoproto`, and `src/python` are built.

## Commands

Build the Python wheel (the `--locked` flag and pinned `maturin==1.14.1` are intentional):

```bash
# Any platform
uv run --no-project --with maturin==1.14.1 maturin build \
  --release --locked \
  --manifest-path src/python/Cargo.toml \
  --interpreter "$(command -v python3)" \
  --out dist

# Windows reference (interpreter path used in this workspace)
uv run --no-project --with maturin==1.14.1 maturin build `
  --release --locked `
  --manifest-path src\python\Cargo.toml `
  --interpreter E:\miniconda\envs\cs\python.exe `
  --out dist
```

Install and run examples:

```bash
pip uninstall -y demoparser2_smoke_parsing
pip install --no-deps dist/demoparser2_smoke_parsing-0.41.4-*.whl
python examples/scoreboard/main.py
```

Rust tests (run from `src/parser`, which is also where `test_demo.dem` must live):

```bash
cd src/parser && cargo test --release            # all tests
cd src/parser && cargo test --release test_name  # single test
```

`test_demo.dem` is gitignored and normally fetched from upstream; a 60 MB copy is present in this workspace. Without it the e2e tests in `src/parser/src/e2e_test.rs` fail to open the file.

Performance harness (`src/parser/src/bin/parse_bench.rs`):

```bash
cd src/parser
cargo run --release --bin parse_bench -- <demo.dem> 5 both   # st | mt | both
CS2_PROF=1  cargo run --release --bin parse_bench -- ...     # per-phase timers
CS2_CKSUM=1 cargo run --release --bin parse_bench -- ...     # golden output hash
```

`PARSE_SPEEDUP_BASELINE.md` records baseline timings and the results of past optimization work; the acceptance rule for performance changes is byte-identical output (verified with `CS2_CKSUM`) plus a green test suite.

CI (`.github/workflows/build.yml`) builds wheels on `windows-latest` and `macos-latest` with Python 3.11.

## Architecture

### Crates

- `src/csgoproto` — generated CS2 protobuf message structs (`protobuf.rs`, `message_type.rs`, `maps.rs`). **The generated Rust is committed**; `build.rs` intentionally regenerates nothing, so builds are reproducible and do not depend on live Protobufs upstream. `update_protos.py` / the crate README describe how to regenerate from SteamDatabase/Protobufs.
- `src/parser` — the parsing core; independent of Python.
- `src/python` — pyo3 extension (`cdylib`, crate/module name `demoparser2_smoke_parsing`) plus `pyproject.toml` (maturin), `demoparser2_smoke_parsing.pyi` stubs, and the Parquet/smoke extras.

### Two-pass parser (`src/parser`)

`Parser::parse_demo` in `src/parser/src/parse_demo.rs` drives:

1. **First pass** (`first_pass/`): one fast scan of the demo framing. Reads `DEM_*` commands, `DEM_SendTables`/`DEM_ClassInfo`, string tables and instance baselines, builds the property-id map (`prop_controller.rs`), records `fullpacket_offsets` (byte offsets where each `svc_FullPacket` / header starts) used as parallel work units, and collects header/userinfo metadata.
2. **Second pass** (`second_pass/`): decodes each fullpacket segment — entity updates (`entities.rs`), game events (`game_events.rs`), string tables, other net messages, then `collect_data.rs` turns the decoded values into columnar output.

The hot path for entity data is `Entity::decode_entity_update` → `collect_data.rs`. Packet entities carry only changed fields, so the parser maintains per-entity state and baselines; a value at tick N may originate from an earlier tick.

Output is column-oriented: `DemoOutput { df: AHashMap<u32, PropColumn>, df_per_player, game_events, ... }` (see `second_pass/variants.rs` for `VarVec`/`Variant`). Multi-threaded parses produce one `SecondPassOutput` per fullpacket segment which `combine_outputs`/`combine_dfs` merge; `ParsingMode::{Normal,ForceSingleThreaded,ForceMultiThreaded}` selects this, with `check_multithreadability` returning false for props that need cross-tick state. `Normal` falls back to single-threaded when needed. A process-wide mimalloc global allocator is installed in `parser/src/lib.rs` for MT scaling.

### Python binding (`src/python/src/lib.rs`)

Every public method repeats a similar pipeline:

1. Translate user-friendly prop names with `rm_user_friendly_names` / `rm_map_user_friendly_names`, building `real_name_to_og_name`.
2. Build a `ParserInputs` (`wanted_player_props`, `wanted_events`, `wanted_ticks`, flags like `parse_ents`/`parse_grenades`/`only_header`/`list_props`).
3. Run `Parser` and convert output to **native columns** — a `dict[str, list]` (`NativeColumns`), not pandas/arrow. Upstream documentation under `documentation/python/README.md` still mentions DataFrames; `demoparser2_smoke_parsing.pyi` is the authoritative API surface.

Non-upstream additions live mostly in this file: `decode_smoke_voxel_journal` (seeds + 4-step six-connected flood fill over a 32³ grid, 20 world units/cell, `world = detonation + (grid - 15.5) * 20`), `write_replay_parquet`, `read_replay_parquet_round`, `read_replay_parquet_round_binary`, and `parse_ticks` with `WantedPropState` filtering.

Performance-sensitive details: custom props are dispatched by numeric `prop_info.id` (string matching only for fallbacks), `decode_entity_update` appends events into an existing buffer instead of allocating per field, and single-threaded merges move rather than clone outputs. Keep these invariants if editing those paths.

## Notes

- `dist/` and `*.whl` are gitignored; a prebuilt wheel may already exist there.
- `src/parser/.gitignore` ignores `*.dem`, `main.rs`, and `main.py`; ad-hoc debugging files in that directory are not tracked.
- Keep the upstream MIT `LICENSE` and attribution when redistributing a wheel.
