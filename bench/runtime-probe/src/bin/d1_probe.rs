//! Phase 0 probe for the d1-omni-600M text decision graph through ONNX Runtime.
//! Reports start-up time, memory and CPU latency, and compares logits with
//! Python onnxruntime on the same token ids.
//!
//! Usage: d1-probe <libonnxruntime.so> <model.onnx> <inputs.json> <variant> <intra_threads>
//!   variant: key in reference_logits, e.g. model_q4 or model_quantized

use std::error::Error;
use std::time::{Duration, Instant};

use ndarray::Array2;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    input_ids: Vec<i64>,
    marker_pos: Vec<i64>,
}

#[derive(Deserialize)]
struct Inputs {
    cases: Vec<Case>,
    reference_logits: std::collections::HashMap<String, Vec<Vec<f64>>>,
}

/// Reads a memory field (e.g. `VmRSS`, `VmHWM` = peak RSS) from /proc in MiB. Linux only.
fn proc_mib(field: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, lib, model, inputs, variant, threads] = args.as_slice() else {
        return Err("usage: d1-probe <lib> <model.onnx> <inputs.json> <variant> <threads>".into());
    };
    let threads: usize = threads.parse()?;
    let inputs: Inputs = serde_json::from_str(&std::fs::read_to_string(inputs)?)?;
    let reference = inputs
        .reference_logits
        .get(variant)
        .ok_or("variant not in reference_logits")?;

    let t0 = Instant::now();
    let env = ort::init_from(lib)?.build()?;
    let mut session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threads)?
        .commit_from_file(model)?;
    println!("threads              {threads}");
    println!(
        "startup_ms           {:.0}",
        t0.elapsed().as_secs_f64() * 1e3
    );
    println!("rss_after_load_mib   {:.0}", proc_mib("VmRSS:"));

    let mut latencies: Vec<Duration> = Vec::new();
    let mut max_abs_diff = 0.0_f64;
    for round in 0..5 {
        for (case, expected) in inputs.cases.iter().zip(reference) {
            let n = case.input_ids.len();
            let k = case.marker_pos.len();
            let ids = Array2::from_shape_vec((1, n), case.input_ids.clone())?;
            let mask = Array2::<i64>::ones((1, n));
            let prefix = ndarray::arr1(&[0_i64]);
            let markers = Array2::from_shape_vec((1, k), case.marker_pos.clone())?;
            let marker_mask = Array2::<i64>::ones((1, k));
            let qtype = ndarray::arr1(&[2_i64]); // noul

            let t = Instant::now();
            let out = session.run(ort::inputs![
                "input_ids" => TensorRef::from_array_view(&ids)?,
                "attention_mask" => TensorRef::from_array_view(&mask)?,
                "prefix_len" => TensorRef::from_array_view(&prefix)?,
                "marker_pos" => TensorRef::from_array_view(&markers)?,
                "marker_mask" => TensorRef::from_array_view(&marker_mask)?,
                "qtype" => TensorRef::from_array_view(&qtype)?,
            ])?;
            let logits = out["logits"].try_extract_array::<f32>()?;
            let elapsed = t.elapsed();
            if round > 0 {
                latencies.push(elapsed); // round 0 is warm-up
            } else {
                for (i, e) in expected.iter().enumerate() {
                    max_abs_diff = max_abs_diff.max((f64::from(logits[[0, i]]) - e).abs());
                }
                println!(
                    "  {:16} len={n:3} first_ms={:.0}",
                    case.name,
                    elapsed.as_secs_f64() * 1e3
                );
            }
        }
    }
    latencies.sort();
    let pct = |p: f64| latencies[((latencies.len() as f64 - 1.0) * p).round() as usize];
    println!("rss_after_run_mib    {:.0}", proc_mib("VmRSS:"));
    println!("peak_rss_mib         {:.0}", proc_mib("VmHWM:"));
    println!("latency_p50_ms       {:.0}", pct(0.50).as_secs_f64() * 1e3);
    println!("latency_p95_ms       {:.0}", pct(0.95).as_secs_f64() * 1e3);
    println!("max_abs_logit_diff   {max_abs_diff:.2e}");
    Ok(())
}
