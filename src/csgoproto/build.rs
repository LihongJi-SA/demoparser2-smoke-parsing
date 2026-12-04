use std::io::Result;

fn main() -> Result<()> {
    // The tagged source already contains the generated Rust modules. Reusing
    // them makes the wheel reproducible and avoids silently compiling against
    // whatever happens to be current in GameTracking-CS2 on release day.
    println!("cargo::rerun-if-changed=src/protobuf.rs");
    println!("cargo::rerun-if-changed=src/maps.rs");
    println!("cargo::rerun-if-changed=src/message_type.rs");
    Ok(())
}
