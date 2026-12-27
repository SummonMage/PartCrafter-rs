//! Inference for the published 21-block PartCrafter model.
//! Keep the three checkpoints separate, and materialize only the current
//! projection from the mapping. In particular, don't promote all weights at once.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, ops};
use mage_inference::{candle09::Linear, noise::Noise};

use crate::{Options, mesh, vision};

const VISION: &str = "image_encoder_dinov2/model.safetensors";
const DIT: &str = "transformer/diffusion_pytorch_model.safetensors";
const VAE: &str = "vae/diffusion_pytorch_model.safetensors";
const CPU: &Device = &Device::Cpu;
// Transformer: 2048 / 16 heads; VAE: 1024 / 8 heads.
const HEAD_DIM: usize = 128;

fn open(path: &Path) -> Result<VarBuilder<'static>> {
    // SAFETY: checkpoints must remain immutable for the duration of inference.
    unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, CPU) }
        .with_context(|| format!("reading checkpoint {}", path.display()))
}

pub(super) fn linear(w: VarBuilder, x: &Tensor) -> Result<Tensor> {
    let (batch, n, d) = x.dims3()?;
    let weight = w.get_unchecked("weight")?;
    let x = x.reshape((batch * n, d))?;
    let name = w.prefix();
    // Stream only attention and feed-forward weights through optional packing.
    let out = if name.contains(".attention.") || name.contains(".mlp.") ||
        name.contains(".ff.net.") || name.ends_with(".to_out.0") ||
        matches!(name.rsplit('.').next(), Some("to_q" | "to_k" | "to_v"))
    {
        x.apply(&Linear::new(weight, None))?
    } else {
        mage_inference::candle09::matmul(&x, &weight.t()?)?
    };
    let out = if w.contains_tensor("bias") {
        out.broadcast_add(&w.get(out.dim(1)?, "bias")?)?
    } else {
        out
    };
    Ok(out.reshape((batch, n, ()))?)
}

pub(super) fn norm(w: VarBuilder, x: &Tensor, eps: f32) -> Result<Tensor> {
    let d = x.dim(2)?;
    let gain = w.get(d, "weight")?;
    let bias = w.get(d, "bias")?;
    Ok(ops::layer_norm(&x.contiguous()?, &gain, &bias, eps)?)
}

fn ln(w: VarBuilder, x: &Tensor) -> Result<Tensor> {
    norm(w, x, 1e-5)
}

/// [batch, tokens, width] to [batch * heads, tokens, channels].
pub(super) fn heads(x: &Tensor, channels: usize) -> Result<Tensor> {
    let (b, n, _) = x.dims3()?;
    Ok(x.reshape((b, n, (), channels))?
        .transpose(1, 2)?
        .contiguous()?
        .flatten(0, 1)?)
}

/// Keep batch/head order when merging the shared attention output.
pub(super) fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, batch: usize) -> Result<Tensor> {
    let (bh, n, d) = q.dims3()?;
    ensure!(batch > 0 && bh % batch == 0, "invalid attention batch");
    Ok(mage_inference::candle09::geometry::head_attention(q, k, v)?
        .reshape((batch, (), n, d))?
        .transpose(1, 2)?
        .contiguous()?
        .flatten(2, 3)?)
}

#[test]
fn cross_attention_keeps_parts_and_heads_separate() -> Result<()> {
    let q = Tensor::zeros((4, 3, 1), DType::F32, &Device::Cpu)?;
    let v = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((4, 2, 1))?;
    let result = sdpa(&q, &v, &v, 2)?.to_vec3::<f32>()?;
    assert_eq!(result, vec![vec![vec![0.5, 2.5]; 3], vec![vec![4.5, 6.5]; 3]]);
    assert!(sdpa(&q, &v, &v, 3).is_err());
    Ok(())
}

/// The upstream attention processor concatenates the three exported
/// projections and *then* splits Q/K/V within each head (K/V for cross).
fn unpack(projections: &[Tensor], d: usize) -> Result<Vec<Tensor>> {
    let (b, n, _) = projections[0].dims3()?;
    let packed = Tensor::cat(projections, 2)?.reshape((b, n, (), projections.len() * d))?;
    (0..projections.len())
        .map(|i| {
            Ok(packed
                .narrow(3, i * d, d)?
                .transpose(1, 2)?
                .contiguous()?
                .flatten(0, 1)?)
        })
        .collect()
}

struct Kv {
    k: Tensor,
    v: Tensor,
}

impl Kv {
    fn cross(w: VarBuilder, context: &Tensor) -> Result<Self> {
        let normalized;
        let context = if w.contains_tensor("norm_cross.weight") {
            normalized = ln(w.pp("norm_cross"), context)?;
            &normalized
        } else {
            context
        };
        let k = linear(w.pp("to_k"), context)?;
        let v = linear(w.pp("to_v"), context)?;
        let mut kv = unpack(&[k, v], HEAD_DIM)?;
        let v = kv.pop().unwrap();
        let k = kv.pop().unwrap();
        Ok(Self { k, v })
    }
}

fn attention(w: VarBuilder, x: &Tensor, context: Option<&Kv>) -> Result<Tensor> {
    let q = linear(w.pp("to_q"), x)?;
    let local;
    let (q, kv) = if let Some(kv) = context {
        (heads(&q, HEAD_DIM)?, kv)
    } else {
        let k = linear(w.pp("to_k"), x)?;
        let v = linear(w.pp("to_v"), x)?;
        let mut qkv = unpack(&[q, k, v], HEAD_DIM)?;
        local = Kv {
            v: qkv.pop().unwrap(),
            k: qkv.pop().unwrap(),
        };
        (qkv.pop().unwrap(), &local)
    };
    let hidden = if w.contains_tensor("norm_q.weight") {
        let q = ops::rms_norm(&q, &w.get(HEAD_DIM, "norm_q.weight")?, 1e-6)?;
        let k = ops::rms_norm(&kv.k, &w.get(HEAD_DIM, "norm_k.weight")?, 1e-6)?;
        sdpa(&q, &k, &kv.v, x.dim(0)?)?
    } else {
        sdpa(&q, &kv.k, &kv.v, x.dim(0)?)?
    };
    linear(w.pp("to_out.0"), &hidden)
}

fn feed_forward(w: VarBuilder, x: &Tensor, norm: &str) -> Result<Tensor> {
    let hidden = linear(w.pp("ff.net.0.proj"), &ln(w.pp(norm), x)?)?.gelu_erf()?;
    Ok((x + linear(w.pp("ff.net.2"), &hidden)?)?)
}

fn timestep(w: VarBuilder, t: f32, width: usize) -> Result<Tensor> {
    let half = width / 2;
    let mut data = Vec::with_capacity(width);
    for trig in [f32::sin, f32::cos] {
        for i in 0..half {
            let frequency = (-10_000f32.ln() * i as f32 / half as f32).exp();
            data.push(trig(t * frequency));
        }
    }
    let t = Tensor::from_vec(data, (1, 1, width), CPU)?;
    let projected = linear(w.pp("time_proj.linear_1"), &t)?.gelu_erf()?;
    linear(w.pp("time_proj.linear_2"), &projected)
}

fn flow(w: &VarBuilder, z: &Tensor, t: f32, image: &Tensor) -> Result<Tensor> {
    let (parts, tokens, _) = z.dims3()?;
    let projected = linear(w.pp("proj_in"), z)?;
    let width = projected.dim(2)?;
    let time = timestep(w.clone(), t, width)?.repeat((parts, 1, 1))?;
    let ids = w.get((32, width), "part_embedding.weight")?.narrow(0, 0, parts)?;
    let mut x = Tensor::cat(&[time, projected], 1)?.broadcast_add(&ids.unsqueeze(1)?)?;
    let mut skips = Vec::with_capacity(10);
    for i in 0..21 {
        let b = w.pp(format!("blocks.{i}"));
        if i > 10 {
            let skip = skips.pop().context("missing transformer skip")?;
            let cat = Tensor::cat(&[skip, x], 2)?;
            x = ln(b.pp("skip_norm"), &linear(b.pp("skip_linear"), &cat)?)?;
        }
        // In the released config, blocks 0,1,19,20 are part-local. Global
        // blocks see all part tokens, never the other CFG branch.
        let global = (2..=18).contains(&i);
        let input = ln(b.pp("norm1"), &x)?;
        let input = if global {
            input.reshape((1, parts * (tokens + 1), width))?
        } else {
            input
        };
        let attn = attention(b.pp("attn1"), &input, None)?.reshape(x.shape())?;
        x = (x + attn)?;
        // All parts use the same image. Flattening just the queries has the
        // same result as repeating K/V once per part.
        let kv = Kv::cross(b.pp("attn2"), image)?;
        let input = ln(b.pp("norm2"), &x)?.reshape((1, (), width))?;
        let cross = attention(b.pp("attn2"), &input, Some(&kv))?.reshape(x.shape())?;
        x = feed_forward(b, &(x + cross)?, "norm3")?;
        if i < 10 {
            skips.push(x.clone());
        }
    }
    linear(w.pp("proj_out"), &ln(w.pp("norm_out"), &x)?.narrow(1, 1, tokens)?)
}

fn sample(w: VarBuilder, image: &Tensor, opts: &Options) -> Result<Tensor> {
    let n = opts.parts * opts.tokens * 64;
    let noise = Noise::new(opts.seed).latent(n);
    let mut z = Tensor::from_vec(noise, (opts.parts, opts.tokens, 64), CPU)?;
    let null = image.zeros_like()?;
    for step in 0..opts.steps {
        eprintln!("Rectified flow {}/{}", step + 1, opts.steps);
        let t = 1000. * (opts.steps - step) as f32 / opts.steps as f32;
        let mut velocity = flow(&w, &z, t, image)?;
        if opts.guidance > 1. {
            let u = flow(&w, &z, t, &null)?;
            velocity = (&u + (velocity - &u)?.affine(opts.guidance, 0.)?)?;
        }
        z = (z + velocity.affine(-1. / opts.steps as f64, 0.)?)?;
    }
    Ok(z)
}

fn decoder_context(w: &VarBuilder, z: &Tensor) -> Result<Kv> {
    let mut x = linear(w.pp("post_quant"), z)?;
    for i in 0..16 {
        let b = w.pp(format!("decoder.blocks.{i}"));
        let attn = attention(b.pp("attn1"), &ln(b.pp("norm1"), &x)?, None)?;
        x = feed_forward(b, &(x + attn)?, "norm3")?;
    }
    Kv::cross(w.pp("decoder.blocks.16.attn2"), &x)
}

fn features(points: &[[f32; 3]]) -> Result<Tensor> {
    let mut data = Vec::with_capacity(points.len() * 51);
    for &p in points {
        data.extend(p);
        for trig in [f32::sin, f32::cos] {
            for axis in p {
                data.extend((0..8).map(|i| trig(axis * (1 << i) as f32)));
            }
        }
    }
    Ok(Tensor::from_vec(data, (1, points.len(), 51), CPU)?)
}

fn query(w: &VarBuilder, kv: &Kv, points: &[[f32; 3]]) -> Result<Vec<f32>> {
    let b = w.pp("decoder.blocks.16");
    let x = linear(w.pp("decoder.proj_query"), &features(points)?)?;
    let attn = attention(b.pp("attn2"), &ln(b.pp("norm2"), &x)?, Some(kv))?;
    let x = feed_forward(b, &(x + attn)?, "norm3")?;
    let x = ln(w.pp("decoder.norm_out"), &x)?;
    Ok(linear(w.pp("decoder.proj_out"), &x)?.neg()?.flatten_all()?.to_vec1()?)
}

pub(super) fn generate(opts: &Options) -> Result<Vec<mesh::Part>> {
    for name in [VISION, DIT, VAE] {
        let path = opts.weights.join(name);
        ensure!(path.is_file(), "missing checkpoint: {}", path.display());
    }
    eprintln!("Encoding image with DINOv2");
    let pixels = vision::prepare(&opts.image)?;
    let image = vision::encode(open(&opts.weights.join(VISION))?, &pixels)?;
    let z = sample(open(&opts.weights.join(DIT))?, &image, opts)?;
    let vae = open(&opts.weights.join(VAE))?;
    let mut meshes = Vec::with_capacity(opts.parts);
    for part in 0..opts.parts {
        eprintln!("Decoding part {}/{}", part + 1, opts.parts);
        let kv = decoder_context(&vae, &z.narrow(0, part, 1)?)?;
        meshes.push(mesh::extract(opts.resolution, |p| query(&vae, &kv, p))
            .with_context(|| format!("extracting part {}", part + 1))?);
    }
    Ok(meshes)
}
