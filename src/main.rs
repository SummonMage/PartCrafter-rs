use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Parser;

mod mesh;
mod model;
mod vision;

#[derive(Parser)]
#[command(about = "Generate separate 3D parts from an isolated object image on CPU")]
struct Options {
    /// Directory containing the official wgsxm/PartCrafter safetensors.
    #[arg(long)]
    weights: PathBuf,
    /// Prefer a transparent PNG with the background already removed.
    #[arg(long)]
    image: PathBuf,
    /// Combined .obj or .glb with a named object/node for each part.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: u32,
    #[arg(long, default_value_t = 4)]
    parts: usize,
    #[arg(long, default_value_t = 50)]
    steps: usize,
    /// Number of latent vectors per part.
    #[arg(long, default_value_t = 1024)]
    tokens: usize,
    #[arg(long, default_value_t = 7.0)]
    guidance: f64,
    /// Number of cells per axis of the shared spatial grid.
    #[arg(long, default_value_t = 64)]
    resolution: usize,
}

fn main() -> Result<()> {
    let opts = Options::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    ensure!((1..=16).contains(&opts.parts), "--parts must be 1..=16");
    ensure!((1..=2048).contains(&opts.tokens), "--tokens must be 1..=2048");
    ensure!(opts.steps > 0, "--steps must be positive");
    ensure!(opts.guidance.is_finite() && opts.guidance >= 1., "--guidance must be finite and >= 1");
    ensure!((8..=256).contains(&opts.resolution), "--resolution must be 8..=256");
    let format = mesh::Format::from_path(&opts.output)?;
    let meshes = model::generate(&opts)?;
    format.save(&opts.output, &meshes)
}
