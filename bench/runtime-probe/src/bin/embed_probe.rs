//! Phase 0 probe for `fastembed` with a local multilingual embedding model.
//! Model files are read from disk (no Hugging Face download at runtime), the
//! way the production image would ship them.
//!
//! Usage: embed-probe <libonnxruntime.so> <model_dir> <intra_threads>
//!   model_dir: Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q files

use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

use fastembed::{
    InitOptionsUserDefined, Pooling, QuantizationMode, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};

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

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, lib, dir, threads] = args.as_slice() else {
        return Err("usage: embed-probe <lib> <model_dir> <threads>".into());
    };
    let dir = Path::new(dir);
    let read = |f: &str| std::fs::read(dir.join(f));

    let t0 = Instant::now();
    let env = ort::init_from(lib)?.build()?;
    let model = UserDefinedEmbeddingModel::new(
        read("model_optimized.onnx")?,
        TokenizerFiles {
            tokenizer_file: read("tokenizer.json")?,
            config_file: read("config.json")?,
            special_tokens_map_file: read("special_tokens_map.json")?,
            tokenizer_config_file: read("tokenizer_config.json")?,
        },
    )
    .with_pooling(Pooling::Mean)
    .with_quantization(QuantizationMode::Static);
    let options = InitOptionsUserDefined::new()
        .with_environment(env)
        .with_intra_threads(threads.parse()?)
        .with_max_length(256);
    let mut embedder = TextEmbedding::try_new_from_user_defined(model, options)?;
    println!("threads              {threads}");
    println!(
        "startup_ms           {:.0}",
        t0.elapsed().as_secs_f64() * 1e3
    );
    println!("rss_after_load_mib   {:.0}", proc_mib("VmRSS:"));

    // A legal-style chunk is roughly 100-200 words; use a fixed sample.
    let chunk = "Member States shall ensure that a payment service provider applies strong customer \
        authentication where the payer accesses its payment account online, initiates an electronic \
        payment transaction, or carries out any action through a remote channel which may imply a \
        risk of payment fraud or other abuses. "
        .repeat(2);

    let mut latencies: Vec<Duration> = Vec::new();
    for i in 0..60 {
        let t = Instant::now();
        let _ = embedder.embed(vec![chunk.as_str()], None)?;
        if i >= 10 {
            latencies.push(t.elapsed());
        }
    }
    latencies.sort();
    let pct = |p: f64| latencies[((latencies.len() as f64 - 1.0) * p).round() as usize];
    println!("chunk_latency_p50_ms {:.1}", pct(0.50).as_secs_f64() * 1e3);
    println!("chunk_latency_p95_ms {:.1}", pct(0.95).as_secs_f64() * 1e3);

    // Sanity check: same meaning across languages should be closer than unrelated text.
    let texts = [
        "I did not make this payment.",
        "Diese Zahlung habe ich nicht gemacht.",
        "Bu ödemeyi ben yapmadım.",
        "The weather is nice today.",
    ];
    let e = embedder.embed(texts, None)?;
    println!("dim                  {}", e[0].len());
    println!("cos(en,de)           {:.3}", cosine(&e[0], &e[1]));
    println!("cos(en,tr)           {:.3}", cosine(&e[0], &e[2]));
    println!("cos(en,unrelated)    {:.3}", cosine(&e[0], &e[3]));
    println!("peak_rss_mib         {:.0}", proc_mib("VmHWM:"));
    Ok(())
}
