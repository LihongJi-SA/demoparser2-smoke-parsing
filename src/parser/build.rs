use std::io::Result;

fn main() -> Result<()> {
    // This fork ships pre-generated csgoproto modules.
    // Avoid `cargo run` here: it forms a circular wait with this crate and
    // hangs under `cargo check` (debug) when the empty profile arg is passed.
    println!("cargo::rerun-if-changed=../csgoproto/src/protobuf.rs");
    println!("cargo::rerun-if-changed=../csgoproto/src/maps.rs");
    println!("cargo::rerun-if-changed=../csgoproto/src/message_type.rs");
    Ok(())
}
