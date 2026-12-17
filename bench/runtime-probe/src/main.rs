//! Phase 0 runtime probe: load an ONNX model through ONNX Runtime from Rust,
//! report memory, start-up time and single-row CPU latency, and check that
//! Rust scores match the Python reference.
//!
//! Usage: runtime-probe <libonnxruntime.so> <model.onnx> <reference.json>

use std::error::Error;
use std::time::{Duration, Instant};

use ndarray::Array2;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    input_name: String,
    n_features: usize,
    rows: Vec<Vec<f32>>,
    scores: Vec<f64>,
}

/// Resident set size of this process in MiB, read from /proc (Linux only).
fn rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, lib, model, reference] = args.as_slice() else {
        return Err(
            "usage: runtime-probe <libonnxruntime.so> <model.onnx> <reference.json>".into(),
        );
    };

    let reference: Reference = serde_json::from_str(&std::fs::read_to_string(reference)?)?;
    println!("rss_start_mib        {:.1}", rss_mib());

    let t0 = Instant::now();
    let env = ort::init_from(lib)?.build()?;
    let mut session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(1)?
        .commit_from_file(model)?;
    let startup = t0.elapsed();
    println!("startup_ms           {:.1}", startup.as_secs_f64() * 1e3);
    println!("rss_after_load_mib   {:.1}", rss_mib());

    let mut latencies = Vec::with_capacity(reference.rows.len() * 5);
    let mut max_abs_diff = 0.0_f64;
    for round in 0..5 {
        for (row, expected) in reference.rows.iter().zip(&reference.scores) {
            let input = Array2::from_shape_vec((1, reference.n_features), row.clone())?;
            let t = Instant::now();
            let outputs = session.run(ort::inputs![
                reference.input_name.as_str() => TensorRef::from_array_view(&input)?
            ])?;
            let proba = outputs["probabilities"].try_extract_array::<f32>()?;
            let score = f64::from(proba[[0, 1]]);
            latencies.push(t.elapsed());
            if round == 0 {
                max_abs_diff = max_abs_diff.max((score - expected).abs());
            }
        }
    }
    latencies.sort();
    println!("rss_after_run_mib    {:.1}", rss_mib());
    println!("rows                 {}", reference.rows.len());
    println!(
        "latency_p50_us       {:.1}",
        percentile(&latencies, 0.50).as_secs_f64() * 1e6
    );
    println!(
        "latency_p95_us       {:.1}",
        percentile(&latencies, 0.95).as_secs_f64() * 1e6
    );
    println!(
        "latency_p99_us       {:.1}",
        percentile(&latencies, 0.99).as_secs_f64() * 1e6
    );
    println!("max_abs_diff_vs_py   {max_abs_diff:.2e}");

    if max_abs_diff > 1e-5 {
        return Err(format!("parity check failed: {max_abs_diff:.2e} > 1e-5").into());
    }
    Ok(())
}
