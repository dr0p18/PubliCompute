//! Standalone CLI wrapper around `gguf_partial` for local GGUF inspection and layer-range slicing.

#![cfg(not(test))]

#[allow(dead_code)]
#[path = "../contribution.rs"]
mod contribution;
#[allow(dead_code)]
#[path = "../gguf_partial.rs"]
mod gguf_partial;
#[allow(dead_code)]
#[path = "../custom_cache.rs"]
mod custom_cache;
#[allow(dead_code)]
#[path = "../models.rs"]
mod models;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use gguf_partial::{DiskSpace, LocalFileSource, RecomposeOptions, StageSliceSpec};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Slice {
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        layer_start: u32,
        #[arg(long, allow_hyphen_values = true, value_parser = parse_layer_end)]
        layer_end: LayerEnd,
        #[arg(long)]
        external_ple: bool,
        /// Keep the fused MTP block in a tail slice.
        #[arg(long)]
        include_mtp: bool,
        #[arg(long = "drop-tensor")]
        drop_tensors: Vec<String>,
    },
    Inspect {
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
    },
}

#[derive(Clone)]
struct LayerEnd(Option<u32>);

fn parse_layer_end(value: &str) -> Result<LayerEnd, &'static str> {
    if value == "-1" {
        return Ok(LayerEnd(None));
    }
    value
        .parse()
        .ok()
        .filter(|&end| end > 0)
        .map(|end| LayerEnd(Some(end)))
        .ok_or("expected a positive layer number or -1")
}

async fn open_inputs(mut input: Vec<PathBuf>) -> anyhow::Result<LocalFileSource> {
    if let [path] = input.as_slice() {
        input = gguf_partial::local_split_paths(path).await?;
    }
    Ok(LocalFileSource::new(&input)?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Inspect { input } => {
            let model = gguf_partial::inspect(&mut open_inputs(input).await?).await?;
            println!("{}", serde_json::to_string(&model)?);
        }
        Command::Slice {
            input,
            output,
            layer_start,
            layer_end,
            external_ple,
            include_mtp,
            drop_tensors,
        } => {
            let mut source = open_inputs(input).await?;
            let spec = StageSliceSpec {
                layer_start,
                layer_end: layer_end.0,
                external_ple,
                include_mtp,
                drop_tensors,
                expected_header_sha256: None,
            };
            let options = RecomposeOptions {
                disk_reserve_bytes: 0,
                ..Default::default()
            };
            let report =
                gguf_partial::recompose(&mut source, &spec, &output, &DiskSpace, &options).await?;
            eprintln!(
                "Wrote {} tensors ({} bytes) to {}",
                report.tensor_sha256.len(),
                report.output_bytes,
                output.display()
            );
        }
    }
    Ok(())
}
