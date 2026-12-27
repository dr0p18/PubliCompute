//! Shared sampling for the tail, reference, and verifier. At zero temperature
//! choose the earliest maximum. Otherwise add Gumbel noise to every
//! temperature-scaled logit and take the maximum, which draws from the softmax
//! distribution. The noise depends only on the conversation, the step and the
//! token ID, so two similar distributions sampled at the same step usually pick
//! the same token: this is what lets a draft agree with the main model.
//! Report the selected token's log probability over the full vocabulary at
//! temperature one so this score describes the underlying distribution.

pub fn argmax(l: &[f32]) -> usize {
    indice_del_massimo(l, massimo(l)).unwrap_or(0)
}

/// Reject rows without a finite maximum. Sampling cannot choose a meaningful
/// token from an empty row, all NaNs, or infinite maximum.
pub fn riga_valida(l: &[f32]) -> Result<f32, String> {
    if l.is_empty() {
        return Err("empty logit row".into());
    }
    let m = massimo(l);
    if m.is_finite() {
        Ok(m)
    } else {
        Err(format!("invalid logit row: maximum {m} (all NaN or infinite); no token to sample"))
    }
}

/// Approximate exp for nonpositive inputs with range reduction and a degree-six
/// polynomial. The loop can vectorize without a math-library call. Inputs
/// below -87 return zero.
#[inline(always)]
pub fn exp_veloce(x: f32) -> f32 {
    let x = x.max(-87.0);
    const MAGIA: f32 = 12_582_912.0; // Bias additions round the exponent using the spacing of f32 around this value.
    let n = (x * std::f32::consts::LOG2_E + MAGIA) - MAGIA;
    let r = (x - n * 0.693_145_75) - n * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    let bits = ((n as i32 + 127) as u32) << 23;
    p * f32::from_bits(bits)
}

/// The lanes let the maximum reduction vectorize. NaN values do not become maxima.
#[inline]
fn massimo(l: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; 16];
    let mut it = l.chunks_exact(16);
    for c in &mut it {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a = if v > *a { v } else { *a };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &a in acc.iter().chain(it.remainder()) {
        m = if a > m { a } else { m };
    }
    m
}

/// Return the first position of a known maximum.
#[inline]
fn indice_del_massimo(l: &[f32], m: f32) -> Option<usize> {
    l.iter().position(|&v| v == m)
}

const BLOCCO: usize = 256;
const GRUPPO: usize = 4 * BLOCCO;

/// Compute shifted exponentials in blocks. Independent f32 accumulators shorten
/// dependency chains, and the f64 sum across blocks limits rounding error.
fn logsumexp_con_max(l: &[f32], m: f32) -> f64 {
    if !m.is_finite() {
        return m as f64;
    }
    let mut tot = 0.0f64;
    let mut buf = [0.0f32; GRUPPO];
    for gruppo in l.chunks(GRUPPO) {
        for (b, &v) in buf.iter_mut().zip(gruppo) {
            *b = exp_veloce(v - m);
        }
        let e = &buf[..gruppo.len()];
        if e.len() == GRUPPO {
            let (b0, r) = e.split_at(BLOCCO);
            let (b1, r) = r.split_at(BLOCCO);
            let (b2, b3) = r.split_at(BLOCCO);
            let (mut s0, mut s1, mut s2, mut s3) = (-0.0f32, -0.0f32, -0.0f32, -0.0f32);
            for i in 0..BLOCCO {
                s0 += b0[i];
                s1 += b1[i];
                s2 += b2[i];
                s3 += b3[i];
            }
            tot += s0 as f64;
            tot += s1 as f64;
            tot += s2 as f64;
            tot += s3 as f64;
        } else {
            for block in e.chunks(BLOCCO) {
                let s: f32 = block.iter().sum();
                tot += s as f64;
            }
        }
    }
    m as f64 + tot.ln()
}

pub fn logsumexp(l: &[f32]) -> f64 {
    logsumexp_con_max(l, massimo(l))
}

pub fn logprob(l: &[f32], token: usize) -> f32 {
    (l[token] as f64 - logsumexp(l)) as f32
}

/// Per-step top probabilities used to compare distributions. JSONL keys c and s
/// identify the conversation and step, and t holds token and log-probability pairs.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct RecTop {
    pub c: u64,
    pub s: u32,
    pub t: Vec<(i32, f32)>,
}

/// Return up to k token and log-probability pairs in descending score order.
/// Lower token IDs break ties.
pub fn top_k(l: &[f32], k: usize) -> Vec<(i32, f32)> {
    let k = k.min(l.len());
    if k == 0 {
        return Vec::new();
    }
    let lse = logsumexp(l);
    let mut idx: Vec<u32> = (0..l.len() as u32).collect();
    let ord = |a: &u32, b: &u32| l[*b as usize].partial_cmp(&l[*a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, ord);
        idx.truncate(k);
    }
    idx.sort_by(ord);
    idx.into_iter().map(|i| (i as i32, (l[i as usize] as f64 - lse) as f32)).collect()
}

pub fn scrivi_top(path: &str, recs: &[RecTop]) -> Result<(), String> {
    let mut s = String::new();
    for r in recs {
        s.push_str(&serde_json::to_string(r).map_err(|e| e.to_string())?);
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("{path}: {e}"))
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Mix the process seed with the conversation ID so equal step indices
/// in two conversations give independent draws.
pub fn seme_conversazione(radice: u64, conversation_id: u64) -> u64 {
    let mut s = radice ^ conversation_id.wrapping_mul(0xA24B_AED4_963E_E407);
    let a = splitmix64(&mut s);
    let mut s2 = a ^ 0x5851_F42D_4C95_7F2D;
    splitmix64(&mut s2)
}

/// Mix the conversation seed with the token's logical step.
pub fn seed(radice: u64, step: u32) -> u64 {
    let mut s = radice;
    let a = splitmix64(&mut s);
    let mut s3 = a ^ (step as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    splitmix64(&mut s3)
}

/// Optional sampling cutoffs. Greedy selection ignores both. A zero top_k
/// and a top_p outside (0, 1) leave the distribution uncut.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tagli {
    pub top_p: f32,
    pub top_k: u32,
}

/// Per-conversation sampling parameters shared by tail verification and drafting.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub root_seed: u64,
    pub cutoffs: Tagli,
    pub ignore_eos: bool,
}

/// Copy logits with every listed token index forced to negative infinity.
/// Out-of-bounds indices are ignored.
pub fn mask_logits(logits: &[f32], masked_ids: &[usize]) -> Vec<f32> {
    let mut out = logits.to_vec();
    for &id in masked_ids {
        if let Some(slot) = out.get_mut(id) {
            *slot = f32::NEG_INFINITY;
        }
    }
    out
}

/// Return the original slice without copying when masking is disabled, or a
/// masked copy when `ignore_eos` is enabled and end-of-generation IDs exist.
pub fn apply_eog_mask<'a>(logits: &'a [f32], ignore_eos: bool, eog_ids: &[usize]) -> std::borrow::Cow<'a, [f32]> {
    if ignore_eos && !eog_ids.is_empty() {
        std::borrow::Cow::Owned(mask_logits(logits, eog_ids))
    } else {
        std::borrow::Cow::Borrowed(logits)
    }
}

/// Pick a draft token from the draft block's logits for the step that will
/// check it. A sampled conversation draws with the cutoffs, seed and step of
/// that check, so the two distributions see the same noise and agree as often
/// as they overlap. Greedy and unknown conversations take the maximum.
pub fn select_draft_token(sampling: Option<&SamplingParams>, logits: &[f32], step: u32, eog_ids: &[usize]) -> Result<i32, String> {
    let ignore_eos = sampling.is_some_and(|s| s.ignore_eos);
    let masked = apply_eog_mask(logits, ignore_eos, eog_ids);
    match sampling {
        Some(s) if s.temperature > 0.0 => campiona_tagli(&masked, s.temperature, s.root_seed, step, s.cutoffs).map(|(t, _)| t as i32),
        _ => {
            riga_valida(&masked)?;
            Ok(argmax(&masked) as i32)
        }
    }
}

impl Tagli {
    pub fn nessuno(&self) -> bool {
        !self.attivo_k_su(usize::MAX) && !self.attivo_p()
    }
    fn attivo_k_su(&self, n: usize) -> bool {
        self.top_k > 0 && (self.top_k as usize) < n
    }
    fn attivo_p(&self) -> bool {
        self.top_p > 0.0 && self.top_p < 1.0
    }
}

/// Pack a candidate so that ascending integer order is descending logit, then
/// ascending index. Selection then compares keys without reading the row.
#[inline]
fn rank_key(v: f32, i: u32) -> u64 {
    // NaN ranks with -inf to keep the order total. Adding zero turns -0.0 into
    // 0.0, so the two tie.
    let v = if v.is_nan() { f32::NEG_INFINITY } else { v + 0.0 };
    let bits = v.to_bits();
    let ascending = if bits >> 31 == 1 { !bits } else { bits | 0x8000_0000 };
    ((!ascending as u64) << 32) | i as u64
}

/// First size of the ranked prefix examined for top_p. It grows fourfold.
const NUCLEUS_PREFIX: usize = 64;

/// Bound on the relative error of `fast_mass`, from the exponential, the f32
/// argument and the short f32 sums.
const FAST_MASS_ERROR: f64 = 1e-4;

/// The weight of a token relative to the maximum m of its row. NaN weighs nothing.
#[inline]
fn weight(v: f32, m: f64, t: f64) -> f64 {
    let w = ((v as f64 - m) / t).exp();
    if w.is_nan() { 0.0 } else { w }
}

/// Approximate total weight of a row, several times faster than adding `weight`.
fn fast_mass(l: &[f32], m: f32, temperature: f32) -> f64 {
    l.chunks(BLOCCO)
        .map(|block| {
            let mut lanes = [0.0f32; 8];
            let mut it = block.chunks_exact(8);
            for c in &mut it {
                for (a, &v) in lanes.iter_mut().zip(c) {
                    *a += exp_veloce((v - m) / temperature);
                }
            }
            let rest: f32 = it.remainder().iter().map(|&v| exp_veloce((v - m) / temperature)).sum();
            (lanes.iter().sum::<f32>() + rest) as f64
        })
        .sum()
}

/// Leave in keys the tokens that survive top_k and then top_p, in no useful
/// order (the index is the low half of each key). The nucleus is the shortest
/// probability-ranked prefix reaching top_p of the remaining mass, added in
/// rank order.
fn survivors(l: &[f32], m: f32, temperature: f32, tagli: Tagli, keys: &mut Vec<u64>) {
    keys.clear();
    let cut_k = tagli.attivo_k_su(l.len());
    keys.extend(l.iter().enumerate().map(|(i, &v)| rank_key(v, i as u32)));
    if cut_k {
        let k = tagli.top_k as usize;
        keys.select_nth_unstable(k - 1);
        keys.truncate(k);
    }
    if !tagli.attivo_p() {
        return;
    }
    let (mf, m, t, p) = (m, m as f64, temperature as f64, tagli.top_p as f64);
    let w = |key: u64| weight(l[key as u32 as usize], m, t);
    // The rank-order total is known only after ranking everything, but bounds
    // on it are usually enough. Try a cheap estimate of the whole row first,
    // then an exact sum in whatever order the keys are in.
    if !cut_k && temperature <= 1e34 {
        let mass = fast_mass(l, mf, temperature);
        if cut_nucleus(keys, w, p * mass * (1.0 - FAST_MASS_ERROR), p * mass * (1.0 + FAST_MASS_ERROR)) {
            return;
        }
    }
    let mass: f64 = keys.iter().map(|&k| w(k)).sum();
    let error = 2.0 * keys.len() as f64 * f64::EPSILON;
    if cut_nucleus(keys, w, p * mass * (1.0 - error), p * mass * (1.0 + error)) {
        return;
    }
    // The threshold lies within rounding of a partial sum, so settle it with
    // the rank-order total itself.
    keys.sort_unstable();
    let threshold = p * keys.iter().map(|&k| w(k)).sum::<f64>();
    let mut acc = 0.0;
    if let Some(j) = keys.iter().position(|&k| {
        acc += w(k);
        acc >= threshold
    }) {
        keys.truncate(j + 1);
    }
}

/// Find the bucket that contains the cutoff by weight, then rank just that
/// bucket. Buckets are monotone in the logit, and ties remain in one bucket.
/// A cutoff within rounding error falls back to the rank-order calculation.
fn bucket_cutoff(l: &[f32], m: f32, temperature: f32, p: f32, keys: &mut Vec<u64>) -> Option<usize> {
    const BUCKETS: usize = 256;
    // Few high logits usually mean the short ranked prefix already suffices.
    let wide = || l.iter().step_by(128).filter(|&&v| v >= m - 8.0 * temperature).take(16).count() == 16;
    if l.len() < 4096 || !wide() {
        return None;
    }
    // Sample the range to give nearly flat rows finer buckets. Outliers
    // still contribute to the last bucket, even below this sampled range.
    let floor = l.iter().step_by(64).copied().fold(m, f32::min).max(m - 32.0 * temperature);
    if m - floor <= 1e-30 {
        return None;
    }
    let scale = (BUCKETS - 1) as f32 / (m - floor).max(f32::MIN_POSITIVE);
    let bucket = |v: f32| {
        // Adding 2^23 rounds the coordinate to the nearest integer, which
        // fits in the low eight bits of the resulting mantissa.
        let coordinate = ((m - v) * scale).min((BUCKETS - 1) as f32);
        ((8_388_608.0 + coordinate).to_bits() as usize) & (BUCKETS - 1)
    };
    let (mf, t) = (m as f64, temperature as f64);
    let inv_t = t.recip();
    let mut mass = [0.0; BUCKETS];
    let mut weights = [0.0; BLOCCO];
    for block in l.chunks(BLOCCO) {
        for (w, &v) in weights.iter_mut().zip(block) {
            *w = bucket_weight((v as f64 - mf) * inv_t);
        }
        for (&v, &w) in block.iter().zip(&weights) {
            mass[bucket(v)] += w;
        }
    }
    let total = mass.iter().sum::<f64>();
    let threshold = p as f64 * total;
    // Bound the weight approximation and the two different accumulation
    // orders, in both the threshold and its running sum.
    let error = total * (2.0e-11 + 4.0 * l.len() as f64 * f64::EPSILON);
    let (low, high) = (threshold - error, threshold + error);
    let mut acc = 0.0;
    let mut cutoff = 0;
    while cutoff < BUCKETS && acc + mass[cutoff] < low {
        acc += mass[cutoff];
        cutoff += 1;
    }
    if cutoff == BUCKETS || acc + mass[cutoff] < high {
        return None;
    }
    keys.clear();
    keys.extend(l.iter().enumerate().filter_map(|(i, &v)| (bucket(v) == cutoff).then(|| rank_key(v, i as u32))));
    keys.sort_unstable();
    for &key in keys.iter() {
        let last = key as u32 as usize;
        acc += weight(l[last], mf, t);
        if acc >= low {
            return (acc >= high).then_some(last);
        }
    }
    None
}

/// Vectorizable exp for the bucket sums. Range reduction leaves |r| <= ln(2)/2,
/// where the degree-ten Taylor remainder is below 3e-13. Clipping the low
/// tail makes a negligible absolute difference since the maximum weighs one.
#[inline(always)]
fn bucket_weight(x: f64) -> f64 {
    let x = x.max(-700.0);
    const BIAS: f64 = 6_755_399_441_055_744.0;
    let biased = x * std::f64::consts::LOG2_E + BIAS;
    let n = biased - BIAS;
    let r = x - n * std::f64::consts::LN_2;
    let r2 = r * r;
    let r4 = r2 * r2;
    let low = (1.0 + r) + r2 * (0.5 + r / 6.0);
    let mid = (1.0 / 24.0 + r / 120.0) + r2 * (1.0 / 720.0 + r / 5040.0);
    let high = (1.0 / 40320.0 + r / 362880.0) + r2 / 3628800.0;
    let p = low + r4 * (mid + r4 * high);
    let power = (biased.to_bits() << 52).wrapping_add(1023u64 << 52);
    p * f64::from_bits(power)
}

/// Truncate keys to the nucleus, knowing only that its threshold lies between
/// low and high. Return false if a partial sum falls between the two, since
/// then they do not say where the nucleus ends. Rank only as much of the
/// vocabulary as needed.
fn cut_nucleus(keys: &mut Vec<u64>, w: impl Fn(u64) -> f64, low: f64, high: f64) -> bool {
    let (mut ranked, mut size, mut acc) = (0, NUCLEUS_PREFIX, 0.0f64);
    while ranked < keys.len() {
        let end = size.min(keys.len());
        if end < keys.len() {
            keys[ranked..].select_nth_unstable(end - ranked - 1);
        }
        keys[ranked..end].sort_unstable();
        for j in ranked..end {
            acc += w(keys[j]);
            if acc >= low {
                if acc < high {
                    return false;
                }
                keys.truncate(j + 1);
                return true;
            }
        }
        ranked = end;
        size *= 4;
    }
    false
}

/// Map 64 random bits to the open interval (0, 1).
#[inline]
fn open_unit(bits: u64) -> f64 {
    let u = ((bits >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    // The highest values round up to one, where the noise would be infinite.
    u.min(1.0 - f64::EPSILON / 2.0)
}

/// The uniform draw that belongs to one token at one step.
#[inline]
fn token_uniform(step_seed: u64, i: usize) -> f64 {
    open_unit(token_bits(step_seed, i))
}

#[inline]
fn token_bits(step_seed: u64, i: usize) -> u64 {
    let mut s = step_seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    splitmix64(&mut s)
}

#[inline]
fn gumbel(u: f64) -> f64 {
    -(-u.ln()).ln()
}

/// No draw from `token_uniform` gives noise this large: the largest is below 37.
const GUMBEL_BOUND: f64 = 38.0;
/// Larger than exp(-10) plus the rounding allowance below.
const EXP_MINUS_10: f64 = 4.6e-5;

/// Return the candidate with the largest perturbed score, and the score.
/// Ties go to the lower index and NaN scores never win. `top` is the first
/// maximum of the row and must be among the candidates. Most of a vocabulary
/// is far below the leader, so skip the logarithms when they cannot change
/// the result.
fn gumbel_max(
    l: &[f32], m: f64, t: f64, step_seed: u64, top: usize,
    candidates: impl Iterator<Item = usize>, eligible: impl Fn(usize) -> bool,
) -> (usize, f64) {
    let mut best = top;
    let mut best_score = gumbel(token_uniform(step_seed, top));
    let uniform_bound = |score: f64| ((1.0 - (-score).exp() - f64::EPSILON) * (1u64 << 53) as f64) as u64;
    let mut lower_uniform = uniform_bound(best_score);
    for i in candidates {
        let bits = token_bits(step_seed, i);
        // Even a maximum logit needs this much uniform noise to catch up.
        if bits >> 11 < lower_uniform || !eligible(i) {
            continue;
        }
        let scaled = (l[i] as f64 - m) / t;
        // The noise this token needs to catch up.
        let needed = best_score - scaled;
        if needed >= GUMBEL_BOUND {
            continue;
        }
        let u = open_unit(bits);
        // gumbel(u) < needed when u < exp(-exp(-needed)), and exp(-x) > 1 - x.
        // Past 10 most draws are settled without computing exp(-needed), and
        // the epsilon keeps rounding on the safe side.
        if needed > 10.0 && (u <= 1.0 - EXP_MINUS_10 || u <= 1.0 - (-needed).exp() - f64::EPSILON) {
            continue;
        }
        let score = scaled + gumbel(u);
        if score > best_score || (score == best_score && i < best) {
            best = i;
            best_score = score;
            lower_uniform = uniform_bound(score);
        }
    }
    (best, best_score)
}

/// Draw at a positive temperature. Return the winner and its score, and tell
/// whether `reported` survived the cutoffs.
fn draw(l: &[f32], mf: f32, temperature: f32, root_seed: u64, step: u32, tagli: Tagli, reported: Option<usize>) -> Result<(usize, f64, bool), String> {
    let top = indice_del_massimo(l, mf).ok_or("no maximum found")?;
    let (m, t) = (mf as f64, temperature as f64);
    let step_seed = seed(root_seed, step);
    let cut_k = tagli.attivo_k_su(l.len());
    if !cut_k && !tagli.attivo_p() {
        let (token, score) = gumbel_max(l, m, t, step_seed, top, 0..l.len(), |_| true);
        return Ok((token, score, true));
    }
    RANKS.with(|r| {
        let keys = &mut *r.borrow_mut();
        let cutoff = if cut_k { None } else { bucket_cutoff(l, mf, temperature, tagli.top_p, keys) };
        if let Some(last) = cutoff {
            let eligible = |i: usize| l[i] > l[last] || l[i] == l[last] && i <= last;
            let (token, score) = gumbel_max(l, m, t, step_seed, top, 0..l.len(), eligible);
            return Ok((token, score, reported.is_none_or(eligible)));
        }
        survivors(l, mf, temperature, tagli, keys);
        let (token, score) = gumbel_max(l, m, t, step_seed, top, keys.iter().map(|&k| k as u32 as usize), |_| true);
        let kept = reported.is_none_or(|r| keys.iter().any(|&k| k as u32 as usize == r));
        Ok((token, score, kept))
    })
}

/// Sample one row and return its token and unadjusted log probability.
/// Reject invalid logits before choosing a token.
pub fn sampling(l: &[f32], temperature: f32, root_seed: u64, step: u32) -> Result<(usize, f32), String> {
    campiona_tagli(l, temperature, root_seed, step, Tagli::default())
}

/// Apply the supplied cutoffs to the draw and score against the full distribution.
pub fn campiona_tagli(l: &[f32], temperature: f32, root_seed: u64, step: u32, tagli: Tagli) -> Result<(usize, f32), String> {
    crate::timings::misura(crate::timings::Fase::Campiona, || campiona_(l, temperature, root_seed, step, tagli))
}

/// Sample without updating timers so a caller can time several rows together.
fn campiona_(l: &[f32], temperature: f32, root_seed: u64, step: u32, tagli: Tagli) -> Result<(usize, f32), String> {
    let mf = riga_valida(l)?;
    let tok = if temperature <= 0.0 {
        indice_del_massimo(l, mf).ok_or("no maximum found")?
    } else {
        draw(l, mf, temperature, root_seed, step, tagli, None)?.0
    };
    Ok((tok, (l[tok] as f64 - logsumexp_con_max(l, mf)) as f32))
}

/// Result of replaying a sampled position with the verifier's logits and
/// the same deterministic seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosSeme {
    pub discorda: bool,
    /// On disagreement, measure how far the reported token was from winning.
    /// At positive temperature it is 1 - exp(-d), where d is how much its logit
    /// would have had to grow, and 1 if the cutoffs excluded it. Greedy sampling
    /// uses the difference in probabilities. A small margin can result from
    /// small numerical differences.
    pub margine: f32,
}

/// Replay the sample at step with the supplied logits and compare it with
/// riportato. Return a row error if the logits cannot be sampled.
pub fn controlla_seme(l: &[f32], temperature: f32, root_seed: u64, step: u32, riportato: usize) -> Result<PosSeme, String> {
    controlla_seme_tagli(l, temperature, root_seed, step, riportato, Tagli::default())
}

/// Replay a sample using its original temperature and cutoffs.
pub fn controlla_seme_tagli(l: &[f32], temperature: f32, root_seed: u64, step: u32, riportato: usize, tagli: Tagli) -> Result<PosSeme, String> {
    let mf = riga_valida(l)?;
    if riportato >= l.len() {
        return Ok(PosSeme { discorda: true, margine: 1.0 });
    }
    if temperature <= 0.0 {
        let am = indice_del_massimo(l, mf).ok_or("no maximum found")?;
        if am == riportato {
            return Ok(PosSeme { discorda: false, margine: 0.0 });
        }
        let lse = logsumexp_con_max(l, mf);
        let (pa, pr) = ((l[am] as f64 - lse).exp(), (l[riportato] as f64 - lse).exp());
        return Ok(PosSeme { discorda: true, margine: (pa - pr).max(0.0) as f32 });
    }
    let (winner, best_score, kept) = draw(l, mf, temperature, root_seed, step, tagli, Some(riportato))?;
    if !kept {
        return Ok(PosSeme { discorda: true, margine: 1.0 });
    }
    if winner == riportato {
        return Ok(PosSeme { discorda: false, margine: 0.0 });
    }
    let t = temperature as f64;
    let score = (l[riportato] as f64 - mf as f64) / t + gumbel(token_uniform(seed(root_seed, step), riportato));
    if score.is_nan() {
        return Ok(PosSeme { discorda: true, margine: 1.0 });
    }
    let gap = (best_score - score).max(0.0);
    Ok(PosSeme { discorda: true, margine: (1.0 - (-gap * t).exp()).clamp(0.0, 1.0) as f32 })
}

/// Test helper that deterministically substitutes the highest-scoring other
/// token for a fraction of positions. It reports the substituted token's
/// real log probability to exercise the seed check.
pub fn pilota(l: &[f32], scelto: usize, root_seed: u64, step: u32, frazione: f64, sale: u64) -> Option<usize> {
    if frazione <= 0.0 {
        return None;
    }
    let mut st = seed(root_seed ^ sale.wrapping_mul(0x9E37_79B9_7F4A_7C15), step ^ 0x5bd1_e995);
    let u = (splitmix64(&mut st) >> 11) as f64 / (1u64 << 53) as f64;
    if u >= frazione {
        return None;
    }
    let mut best: Option<usize> = None;
    for (i, &v) in l.iter().enumerate() {
        if i == scelto || !v.is_finite() {
            continue;
        }
        if best.is_none_or(|b| v > l[b]) {
            best = Some(i);
        }
    }
    best
}

thread_local! {
    /// Rank keys, kept per thread so sampling reuses the allocation.
    static RANKS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub type ParamRiga = (f32, u64, u32);

/// A zero request selects up to four workers. Bound the count by rows and
/// keep at least one worker in the calculation.
pub fn thread_effettivi(richiesti: usize, n: usize) -> usize {
    let t = if richiesti == 0 { n.min(4) } else { richiesti };
    t.min(n).max(1)
}

/// Sample independent contiguous blocks of rows. Results stay in row order
/// and match sequential sampling. Time the whole operation once, including
/// the parallel work.
pub fn campiona_righe(rows: &[&[f32]], params: &[ParamRiga], thread: usize) -> Vec<Result<(usize, f32), String>> {
    campiona_righe_tagli(rows, params, &vec![Tagli::default(); rows.len()], thread)
}

/// Supply one cutoff configuration per row.
pub fn campiona_righe_tagli(rows: &[&[f32]], params: &[ParamRiga], tagli: &[Tagli], thread: usize) -> Vec<Result<(usize, f32), String>> {
    assert_eq!(rows.len(), params.len(), "row and parameter counts differ");
    assert_eq!(rows.len(), tagli.len(), "row and cutoff counts differ");
    let n = rows.len();
    crate::timings::misura(crate::timings::Fase::Campiona, || {
        let t = thread.min(n).max(1);
        if t == 1 {
            return rows.iter().zip(params).zip(tagli).map(|((l, &(temp, seed, step)), &tg)| campiona_(l, temp, seed, step, tg)).collect();
        }
        let per = n.div_ceil(t);
        std::thread::scope(|sc| {
            let gestori: Vec<_> = rows
                .chunks(per)
                .zip(params.chunks(per))
                .zip(tagli.chunks(per))
                .map(|((rs, ps), ts)| sc.spawn(move || rs.iter().zip(ps).zip(ts).map(|((l, &(temp, seed, step)), &tg)| campiona_(l, temp, seed, step, tg)).collect::<Vec<_>>()))
                .collect();
            gestori.into_iter().flat_map(|h| h.join().expect("sampling thread panicked")).collect()
        })
    })
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn argmax_uses_first_index_on_tie() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn exponential_is_fast_and_accurate() {
        for i in 0..2000 {
            let x = -(i as f32) * 0.045;
            let (a, b) = (exp_veloce(x) as f64, (x as f64).exp());
            assert!((a - b).abs() <= 3e-7 * b + 1e-30, "x={x} {a} {b}");
        }
        assert!(exp_veloce(-1000.0) < 1e-37);
    }

    #[test]
    fn logprob_distribution_sums_to_one() {
        let l = [0.5f32, 1.5, -2.0, 3.0, 0.0];
        let s: f64 = (0..l.len()).map(|i| (logprob(&l, i) as f64).exp()).sum();
        assert!((s - 1.0).abs() < 1e-6, "{s}");
        assert!(logprob(&l, 3) > logprob(&l, 0));
    }

    #[test]
    fn top_k_is_sorted_and_matches_logprob() {
        let l = [0.5f32, 1.5, -2.0, 3.0, 3.0, 0.0];
        let t = top_k(&l, 3);
        assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3, 4, 1]);
        assert_eq!(t[0].1, logprob(&l, 3));
        assert_eq!(t[2].1, logprob(&l, 1));
        assert_eq!(top_k(&l, 99).len(), 6);
        assert!(top_k(&l, 0).is_empty());
    }

    #[test]
    fn zero_temperature_is_greedy_with_logprob() {
        let l = [0.0f32, 2.0, 1.0];
        let (t, lp) = sampling(&l, 0.0, 1, 0).unwrap();
        assert_eq!(t, 1);
        assert_eq!(lp, logprob(&l, 1));
    }

    #[test]
    fn seed_is_deterministic_and_depends_on_inputs() {
        assert_eq!(seed(1, 3), seed(1, 3));
        assert_ne!(seed(1, 3), seed(1, 4));
        assert_ne!(seed(1, 3), seed(2, 3));
    }

    #[test]
    fn all_non_finite_row_returns_error() {
        let nan = [f32::NAN; 40];
        let neg = [f32::NEG_INFINITY; 40];
        let pos = [1.0f32, f32::INFINITY, 2.0];
        for temp in [0.0f32, 0.8] {
            assert!(sampling(&nan, temp, 1, 0).unwrap_err().contains("invalid"));
            assert!(sampling(&neg, temp, 1, 0).is_err());
            assert!(sampling(&pos, temp, 1, 0).is_err());
            assert!(sampling(&[], temp, 1, 0).is_err());
        }
        let buona = [0.0f32, 2.0, 1.0];
        let rows: Vec<&[f32]> = vec![&buona, &nan, &buona];
        let params = [(0.0f32, 1u64, 0u32); 3];
        for th in [1usize, 3] {
            let ris = campiona_righe(&rows, &params, th);
            assert_eq!(ris[0].as_ref().unwrap().0, 1);
            assert!(ris[1].is_err());
            assert_eq!(ris[2].as_ref().unwrap().0, 1);
        }
        assert_eq!(sampling(&[f32::NAN, 1.0, 0.5], 0.0, 1, 0).unwrap().0, 1);
    }

    #[test]
    fn per_conversation_seed_differs_and_matches_reference() {
        let radice = 1u64;
        assert_eq!(seme_conversazione(radice, 3), seme_conversazione(radice, 3));
        assert_ne!(seme_conversazione(radice, 1), seme_conversazione(radice, 2));
        assert_ne!(seme_conversazione(1, 5), seme_conversazione(2, 5));
        // Equal logits at the same step can yield different sequences for different conversations.
        let l: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
        let (a, b) = (seme_conversazione(radice, 1), seme_conversazione(radice, 2));
        for step in 0..8 {
            assert_ne!(seed(a, step), seed(b, step));
        }
        let sa: Vec<usize> = (0..64).map(|s| sampling(&l, 0.8, a, s).unwrap().0).collect();
        let sb: Vec<usize> = (0..64).map(|s| sampling(&l, 0.8, b, s).unwrap().0).collect();
        assert_ne!(sa, sb);
        // Replaying a conversation reproduces the draws made by the tail.
        let sa2: Vec<usize> = (0..64).map(|s| sampling(&l, 0.8, seme_conversazione(radice, 1), s).unwrap().0).collect();
        assert_eq!(sa, sa2);
    }

    #[test]
    fn positive_temperature_is_repeatable_and_matches_distribution() {
        let l: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        assert_eq!(sampling(&l, 0.8, 9, 11).unwrap(), sampling(&l, 0.8, 9, 11).unwrap());
        let (mut mx, mut mn) = (0, 0);
        let (imax, imin) = (argmax(&l), l.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0);
        for step in 0..4000 {
            let (t, _) = sampling(&l, 1.0, 5, step).unwrap();
            mx += (t == imax) as u32;
            mn += (t == imin) as u32;
        }
        assert!(mx > mn * 3, "{mx} {mn}");
    }

    fn righe_casuali(n: usize, voci: usize, pari: bool) -> Vec<Vec<f32>> {
        let mut st = 12345u64;
        (0..n)
            .map(|_| {
                (0..voci)
                    .map(|_| {
                        let v = ((splitmix64(&mut st) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 20.0;
                        // Quantize onto a coarse grid to generate exact ties.
                        if pari { (v * 0.5).round() * 2.0 } else { v }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn parallel_rows_are_bit_identical_to_sequential_rows() {
        for &pari in &[false, true] {
            for &n in &[1usize, 2, 5, 8, 11] {
                let dati = righe_casuali(n, 3000, pari);
                let rows: Vec<&[f32]> = dati.iter().map(|v| v.as_slice()).collect();
                for &temp in &[0.0f32, 0.8, 1.0] {
                    let params: Vec<ParamRiga> = (0..n).map(|i| (temp, 7 + i as u64, i as u32 * 3)).collect();
                    let seq: Vec<(usize, f32)> = rows.iter().zip(&params).map(|(l, &(t, s, p))| sampling(l, t, s, p).unwrap()).collect();
                    for &th in &[1usize, 2, 3, 8] {
                        let par = campiona_righe(&rows, &params, th);
                        assert_eq!(par.len(), seq.len());
                        for (a, b) in par.iter().map(|r| r.as_ref().unwrap()).zip(&seq) {
                            assert_eq!(a.0, b.0, "token n={n} th={th} T={temp} pari={pari}");
                            assert_eq!(a.1.to_bits(), b.1.to_bits(), "logprob n={n} th={th} T={temp} pari={pari}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn empty_rows_and_effective_thread_count() {
        assert!(campiona_righe(&[], &[], 4).is_empty());
        assert_eq!(thread_effettivi(0, 8), 4);
        assert_eq!(thread_effettivi(0, 2), 2);
        assert_eq!(thread_effettivi(1, 8), 1);
        assert_eq!(thread_effettivi(16, 3), 3);
        assert_eq!(thread_effettivi(0, 0), 1);
    }

    // Sequential oracle for checking the vectorized probability calculation.
    fn argmax_vecchio(l: &[f32]) -> usize {
        let mut best = 0usize;
        let mut m = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > m {
                m = v;
                best = i;
            }
        }
        best
    }

    fn logsumexp_vecchio(l: &[f32]) -> f64 {
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if !m.is_finite() {
            return m as f64;
        }
        let mut tot = 0.0f64;
        for block in l.chunks(256) {
            let s: f32 = block.iter().map(|&v| exp_veloce(v - m)).sum();
            tot += s as f64;
        }
        m as f64 + tot.ln()
    }

    /// Cutoffs by ranking the whole vocabulary.
    fn survivors_by_full_sort(l: &[f32], temperature: f32, tagli: Tagli) -> Vec<usize> {
        let key = |i: usize| if l[i].is_nan() { f32::NEG_INFINITY } else { l[i] };
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
        if tagli.attivo_k_su(l.len()) {
            idx.truncate(tagli.top_k as usize);
        }
        if tagli.attivo_p() {
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let w = |i: usize| {
                let w = ((l[i] as f64 - m) / temperature as f64).exp();
                if w.is_nan() { 0.0 } else { w }
            };
            let total: f64 = idx.iter().map(|&i| w(i)).sum();
            let threshold = tagli.top_p as f64 * total;
            let mut acc = 0.0;
            if let Some(j) = idx.iter().position(|&i| {
                acc += w(i);
                acc >= threshold
            }) {
                idx.truncate(j + 1);
            }
        }
        idx.sort_unstable();
        idx
    }

    /// Gumbel-max with no shortcut: every survivor gets its noise.
    fn token_by_brute_force(l: &[f32], temperature: f32, root_seed: u64, step: u32, tagli: Tagli) -> usize {
        if temperature <= 0.0 {
            return argmax_vecchio(l);
        }
        let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let step_seed = seed(root_seed, step);
        let mut best: Option<(usize, f64)> = None;
        let cut = tagli.attivo_k_su(l.len()) || tagli.attivo_p();
        let kept = if cut { survivors_by_full_sort(l, temperature, tagli) } else { (0..l.len()).collect() };
        for i in kept {
            let mut s = step_seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let u = (((splitmix64(&mut s) >> 11) as f64 + 0.5) / (1u64 << 53) as f64).min(1.0 - f64::EPSILON / 2.0);
            let score = (l[i] as f64 - m) / temperature as f64 + -(-u.ln()).ln();
            if !score.is_nan() && best.is_none_or(|(_, b)| score > b) {
                best = Some((i, score));
            }
        }
        best.unwrap().0
    }

    fn reference(l: &[f32], temperature: f32, root_seed: u64, step: u32) -> (usize, f32) {
        let tok = token_by_brute_force(l, temperature, root_seed, step, Tagli::default());
        (tok, (l[tok] as f64 - logsumexp_vecchio(l)) as f32)
    }

    /// Generate rows with different numerical ranges, including ties and infinities.
    fn riga_tipo(seme_riga: u64, voci: usize, kind: usize) -> Vec<f32> {
        let mut st = seme_riga;
        (0..voci)
            .map(|_| {
                let r = splitmix64(&mut st);
                let v = ((r >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 20.0;
                match kind {
                    0 => v,
                    1 => (v * 0.5).round() * 2.0,
                    2 => if r & 7 == 0 { f32::NEG_INFINITY } else { v },
                    3 => v * 500.0 - 3000.0,
                    _ => v * 500.0 + 3000.0,
                }
            })
            .collect()
    }

    #[test]
    fn sampling_is_bit_identical_to_reference() {
        const VOCE: usize = 262_144;
        let temps = [0.0f32, 0.5, 0.8, 1.0];
        for i in 0..200usize {
            let l = riga_tipo(1000 + i as u64 * 7919, VOCE, i % 5);
            let temp = temps[(i / 5) % 4];
            let (a, b) = (sampling(&l, temp, 3 + i as u64, i as u32).unwrap(), reference(&l, temp, 3 + i as u64, i as u32));
            assert_eq!(a.0, b.0, "token at row {i}, T={temp}");
            assert_eq!(a.1.to_bits(), b.1.to_bits(), "log probability at row {i}, T={temp}");
            assert_eq!(argmax(&l), argmax_vecchio(&l), "argmax at row {i}");
            assert_eq!(logsumexp(&l).to_bits(), logsumexp_vecchio(&l).to_bits(), "logsumexp at row {i}");
        }
        // Exercise partial vector lanes, partial blocks, and invalid rows.
        for &n in &[1usize, 2, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 2049, 5000] {
            for kind in 0..5 {
                let l = riga_tipo(n as u64 + kind as u64, n, kind);
                for &temp in &temps {
                    assert_eq!(sampling(&l, temp, 5, 1).unwrap(), reference(&l, temp, 5, 1), "n={n} tipo={kind} T={temp}");
                }
            }
            let tutte_meno_inf = vec![f32::NEG_INFINITY; n];
            let costanti = vec![0.25f32; n];
            let mut con_nan = riga_tipo(n as u64, n, 0);
            con_nan[n / 2] = f32::NAN;
            for &temp in &[0.0f32, 0.8] {
                assert!(sampling(&tutte_meno_inf, temp, 5, 1).is_err());
            }
            for l in [&costanti, &con_nan] {
                if n == 1 && l[0].is_nan() {
                    continue; 
                }
                for &temp in &[0.0f32, 0.8] {
                    let (a, b) = (sampling(l, temp, 5, 1).unwrap(), reference(l, temp, 5, 1));
                    assert_eq!(a.0, b.0);
                    assert_eq!(a.1.to_bits(), b.1.to_bits());
                }
            }
        }
    }

    /// Run the ignored benchmark in release mode to measure optimized sampling.
    #[test]
    #[ignore]
    fn sampling_benchmark() {
        use std::time::Instant;
        const VOCE: usize = 262_144;
        for &n in &[8usize, 16] {
            let dati = righe_casuali(n, VOCE, false);
            let rows: Vec<&[f32]> = dati.iter().map(|v| v.as_slice()).collect();
            for &temp in &[0.0f32, 0.8] {
                let params: Vec<ParamRiga> = (0..n).map(|i| (temp, 1 + i as u64, i as u32)).collect();
                let rif = campiona_righe(&rows, &params, 1);
                let ripeti = 20;
                let mut row = format!("rows={n:2} T={temp:.1}");
                for &th in &[1usize, 2, 4, 8] {
                    let t0 = Instant::now();
                    let mut last = Vec::new();
                    for _ in 0..ripeti {
                        last = campiona_righe(&rows, &params, th);
                    }
                    let ms = t0.elapsed().as_secs_f64() * 1000.0 / ripeti as f64;
                    let uguali = last.len() == rif.len() && last.iter().zip(&rif).all(|(a, b)| { let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap()); a.0 == b.0 && a.1.to_bits() == b.1.to_bits() });
                    assert!(uguali, "results differ with {th} threads");
                    row += &format!(" | {} {:.2} ms", if th == 1 { "seq".to_string() } else { format!("{th}thr") }, ms);
                }
                println!("{row} | bit-identici: si");
            }
        }
    }

    // Sampling cutoff cases.

    fn riga_casuale(st: &mut u64, n: usize) -> Vec<f32> {
        (0..n).map(|_| (splitmix64(st) >> 40) as f32 / (1u64 << 24) as f32 * 12.0 - 6.0).collect()
    }

    #[test]
    fn sampling_without_cutoffs_matches_reference_for_1000_rows() {
        let mut st = 42u64;
        for r in 0..1000u32 {
            let l = riga_casuale(&mut st, 50 + (r as usize % 300));
            let temp = [0.0f32, 0.3, 0.8, 1.0, 1.7][r as usize % 5];
            let vecchio = reference(&l, temp, 1000 + r as u64, r);
            for tagli in [Tagli::default(), Tagli { top_p: 1.0, top_k: 0 }, Tagli { top_p: 2.0, top_k: 0 }, Tagli { top_p: 0.0, top_k: 100_000 }] {
                let new = campiona_tagli(&l, temp, 1000 + r as u64, r, tagli).unwrap();
                assert_eq!(new.0, vecchio.0, "row {r}");
                assert_eq!(new.1.to_bits(), vecchio.1.to_bits(), "row {r}");
            }
            let c = sampling(&l, temp, 1000 + r as u64, r).unwrap();
            assert_eq!((c.0, c.1.to_bits()), (vecchio.0, vecchio.1.to_bits()));
        }
    }

    #[test]
    fn top_k_one_is_argmax_at_any_temperature() {
        let mut st = 7u64;
        for r in 0..200u32 {
            let l = riga_casuale(&mut st, 120);
            for temp in [0.0f32, 0.5, 1.0, 2.5] {
                let (t, lp) = campiona_tagli(&l, temp, 9, r, Tagli { top_p: 0.0, top_k: 1 }).unwrap();
                assert_eq!(t, argmax(&l));
                assert_eq!(lp, logprob(&l, t));
            }
        }
        let l = [1.0f32, 5.0, 5.0, 2.0];
        assert_eq!(campiona_tagli(&l, 1.0, 3, 0, Tagli { top_p: 0.0, top_k: 1 }).unwrap().0, 1);
    }

    #[test]
    fn top_k_keeps_only_highest_scores() {
        let mut st = 11u64;
        let l = riga_casuale(&mut st, 200);
        let mut ord: Vec<usize> = (0..l.len()).collect();
        ord.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
        let primi: std::collections::HashSet<usize> = ord[..5].iter().copied().collect();
        let mut visti = std::collections::HashSet::new();
        for step in 0..400u32 {
            let (t, _) = campiona_tagli(&l, 3.0, 5, step, Tagli { top_p: 0.0, top_k: 5 }).unwrap();
            assert!(primi.contains(&t), "token {t} is outside the top five");
            visti.insert(t);
        }
        assert!(visti.len() > 1, "high temperature should sample more than one token");
    }

    #[test]
    fn top_p_keeps_only_nucleus() {
        // Taking log probabilities as logits gives a distribution with known masses.
        let p = [0.15f64, 0.5, 0.05, 0.3];
        let l: Vec<f32> = p.iter().map(|x| x.ln() as f32).collect();
        for step in 0..100u32 {
            assert_eq!(campiona_tagli(&l, 1.0, 1, step, Tagli { top_p: 0.45, top_k: 0 }).unwrap().0, 1);
        }
        let mut visti = std::collections::HashSet::new();
        for step in 0..300u32 {
            let (t, lp) = campiona_tagli(&l, 1.0, 1, step, Tagli { top_p: 0.7, top_k: 0 }).unwrap();
            assert!(t == 1 || t == 3, "token {t} is outside the nucleus");
            // Score the selected token against the full vocabulary even when the draw uses a cutoff.
            assert!((lp as f64 - p[t].ln()).abs() < 1e-5);
            visti.insert(t);
        }
        assert_eq!(visti.len(), 2);
        // The nucleus threshold uses the top_k survivors' mass, which is 0.95 here.
        for step in 0..100u32 {
            let t = campiona_tagli(&l, 1.0, 1, step, Tagli { top_p: 0.6, top_k: 3 }).unwrap().0;
            assert!(t == 1 || t == 3);
        }
    }

    #[test]
    fn cutoffs_are_deterministic_with_same_seed() {
        let mut st = 5u64;
        let l = riga_casuale(&mut st, 300);
        let tg = Tagli { top_p: 0.9, top_k: 40 };
        for step in 0..50u32 {
            assert_eq!(campiona_tagli(&l, 0.8, 77, step, tg).unwrap(), campiona_tagli(&l, 0.8, 77, step, tg).unwrap());
        }
        assert_eq!(campiona_tagli(&l, 0.0, 77, 0, tg).unwrap(), sampling(&l, 0.0, 77, 0).unwrap());
    }

    #[test]
    fn parallel_sampling_with_cutoffs_matches_sequential() {
        let mut st = 3u64;
        let rows: Vec<Vec<f32>> = (0..9).map(|_| riga_casuale(&mut st, 150)).collect();
        let rif: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
        let params: Vec<ParamRiga> = (0..9).map(|i| (0.8, 100 + i as u64, i as u32)).collect();
        let tagli: Vec<Tagli> = (0..9).map(|i| if i % 2 == 0 { Tagli { top_p: 0.8, top_k: 20 } } else { Tagli::default() }).collect();
        let seq: Vec<_> = (0..9).map(|i| campiona_tagli(rif[i], 0.8, 100 + i as u64, i as u32, tagli[i]).unwrap()).collect();
        for th in [1usize, 3, 4] {
            let par: Vec<_> = campiona_righe_tagli(&rif, &params, &tagli, th).into_iter().map(|r| r.unwrap()).collect();
            assert_eq!(par, seq, "thread {th}");
        }
    }

    #[test]
    fn seed_check_accepts_token_sampled_with_cutoffs() {
        let mut st = 13u64;
        let tg = Tagli { top_p: 0.85, top_k: 25 };
        for step in 0..300u32 {
            let l = riga_casuale(&mut st, 180);
            let (tok, _) = campiona_tagli(&l, 0.9, 321, step, tg).unwrap();
            assert!(!controlla_seme_tagli(&l, 0.9, 321, step, tok, tg).unwrap().discorda, "passo {step}");
            let tagliato = l.iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            assert!(controlla_seme_tagli(&l, 0.9, 321, step, tagliato, tg).unwrap().discorda);
            let a = controlla_seme(&l, 0.9, 321, step, tok).unwrap();
            let b = controlla_seme_tagli(&l, 0.9, 321, step, tok, Tagli::default()).unwrap();
            assert_eq!(a, b);
        }
    }

    fn survivors_of(l: &[f32], temperature: f32, tagli: Tagli) -> Vec<usize> {
        let m = riga_valida(l).unwrap();
        let mut keys = Vec::new();
        if !tagli.attivo_k_su(l.len()) && tagli.attivo_p() {
            if let Some(last) = bucket_cutoff(l, m, temperature, tagli.top_p, &mut keys) {
                return l.iter().enumerate().filter_map(|(i, &v)| {
                    (v > l[last] || v == l[last] && i <= last).then_some(i)
                }).collect();
            }
        }
        survivors(l, m, temperature, tagli, &mut keys);
        let mut out: Vec<usize> = keys.iter().map(|&k| k as u32 as usize).collect();
        out.sort_unstable();
        out
    }

    /// Rows that stress ranking: random, tied, with -inf, flat, peaked, with
    /// NaN and signed zeros.
    fn hard_row(seed: u64, n: usize, kind: usize) -> Vec<f32> {
        let mut l = riga_tipo(seed, n, kind % 5);
        match kind {
            5 => l.iter_mut().for_each(|v| *v = 0.25),
            6 => l.iter_mut().for_each(|v| *v *= 1e-3),
            7 => l[n / 3] = 60.0,
            8 => {
                for (i, v) in l.iter_mut().enumerate() {
                    if i % 7 == 3 {
                        *v = f32::NAN;
                    } else if i % 11 == 0 {
                        *v = if i % 2 == 0 { 0.0 } else { -0.0 };
                    }
                }
                l[0] = 1.0;
            }
            // Few levels, so exact partial sums can equal the threshold.
            9 => l.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 2 == 0 { 0.0 } else { -200.0 }),
            _ => {}
        }
        l
    }

    #[test]
    fn partial_nucleus_matches_full_sort() {
        const CLOSEST_TO_ONE: f32 = 0.999_999_94;
        let ps = [1e-6f32, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999_999, CLOSEST_TO_ONE];
        let check = |l: &[f32], temp: f32, tagli: Tagli| {
            assert_eq!(survivors_of(l, temp, tagli), survivors_by_full_sort(l, temp, tagli), "n={} T={temp} {tagli:?}", l.len());
        };
        for &n in &[1usize, 2, 63, 64, 65, 256, 257, 1000, 1025, 5000] {
            for kind in 0..10 {
                let l = hard_row(n as u64 * 31 + kind as u64, n, kind);
                if riga_valida(&l).is_err() {
                    continue;
                }
                for &temp in &[0.1f32, 0.7, 1.0, 5.0] {
                    for &top_p in &ps {
                        for top_k in [0u32, 5, 300] {
                            check(&l, temp, Tagli { top_p, top_k });
                        }
                    }
                }
            }
        }
        for kind in 0..10 {
            let l = hard_row(77 + kind as u64, 248_320, kind);
            for top_p in [0.5f32, 0.9, CLOSEST_TO_ONE] {
                check(&l, 0.7, Tagli { top_p, top_k: 0 });
            }
        }
    }

    #[test]
    fn fast_mass_stays_within_its_error_bound() {
        for kind in 0..10 {
            for n in [1usize, 7, 255, 256, 257, 5000, 248_320] {
                let l = hard_row(5 + kind as u64, n, kind);
                let Ok(m) = riga_valida(&l) else { continue };
                for temp in [1e-3f32, 0.1, 0.7, 1.0, 5.0, 100.0] {
                    let exact: f64 = l.iter().map(|&v| weight(v, m as f64, temp as f64)).sum();
                    let fast = fast_mass(&l, m, temp);
                    assert!((fast - exact).abs() <= 0.5 * FAST_MASS_ERROR * exact, "kind {kind}, n={n}, T={temp}: {fast} vs {exact}");
                }
            }
        }
    }

    #[test]
    fn noise_stays_finite_at_both_ends_of_the_hash() {
        for bits in [0u64, 1 << 11, u64::MAX - (1 << 11), u64::MAX] {
            let u = open_unit(bits);
            assert!(u > 0.0 && u < 1.0, "{bits:x}: {u}");
            assert!(gumbel(u).is_finite() && gumbel(u) < GUMBEL_BOUND, "{bits:x}: {}", gumbel(u));
        }
    }

    #[test]
    fn pruned_gumbel_matches_brute_force() {
        let temps = [0.1f32, 0.3, 0.7, 1.0, 2.0, 5.0];
        let mut st = 99u64;
        for r in 0..6000u32 {
            let n = 1 + (splitmix64(&mut st) % 700) as usize;
            let mut l = hard_row(splitmix64(&mut st), n, r as usize % 10);
            // Spread the rows so the gaps to the leader cover every shortcut.
            let scale = [0.1f32, 1.0, 3.0, 10.0][r as usize / 10 % 4];
            l.iter_mut().for_each(|v| *v *= scale);
            if riga_valida(&l).is_err() {
                continue;
            }
            let temp = temps[r as usize % temps.len()];
            for tagli in [Tagli::default(), Tagli { top_p: 0.9, top_k: 0 }, Tagli { top_p: 0.0, top_k: 40 }] {
                let got = campiona_tagli(&l, temp, 4242, r, tagli).unwrap().0;
                assert_eq!(got, token_by_brute_force(&l, temp, 4242, r, tagli), "row {r}, n={n}, T={temp}, {tagli:?}");
            }
        }
        // A leader followed by a crowd at a fixed distance: the crowd wins
        // rarely, and the shortcuts must keep every one of those wins.
        for gap in [9.0f32, 10.5, 12.0, 15.0, 20.0, 36.0, 40.0] {
            let mut l = vec![0.0f32; 50_000];
            l[100] = gap;
            for step in 0..40u32 {
                let got = campiona_tagli(&l, 1.0, 7, step, Tagli::default()).unwrap().0;
                assert_eq!(got, token_by_brute_force(&l, 1.0, 7, step, Tagli::default()), "gap {gap}, step {step}");
            }
        }
    }

    /// Chi-square of the draws against the softmax over the surviving tokens.
    #[test]
    fn gumbel_draws_follow_softmax() {
        const DRAWS: u32 = 200_000;
        let l = [2.0f32, 1.0, 0.5, 0.0, -0.5, 1.5, -1.0, 0.8, -2.0, 0.3];
        let temp = 0.7f32;
        // Critical value at one in a thousand for each number of degrees of freedom.
        let critical = [0.0, 10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88];
        for tagli in [Tagli::default(), Tagli { top_p: 0.0, top_k: 4 }, Tagli { top_p: 0.8, top_k: 0 }, Tagli { top_p: 0.9, top_k: 5 }] {
            let kept = survivors_by_full_sort(&l, temp, tagli);
            let mass: Vec<f64> = kept.iter().map(|&i| (l[i] as f64 / temp as f64).exp()).collect();
            let total: f64 = mass.iter().sum();
            let mut seen = [0u32; 10];
            for step in 0..DRAWS {
                seen[campiona_tagli(&l, temp, 31, step, tagli).unwrap().0] += 1;
            }
            assert_eq!(kept.iter().map(|&i| seen[i]).sum::<u32>(), DRAWS, "{tagli:?}: a cut token was drawn");
            let chi: f64 = kept.iter().zip(&mass).map(|(&i, w)| {
                let expected = w / total * DRAWS as f64;
                (seen[i] as f64 - expected).powi(2) / expected
            }).sum();
            println!("{tagli:?}: {} survivors, chi-square {chi:.2}", kept.len());
            assert!(chi < critical[kept.len() - 1], "{tagli:?}: chi-square {chi}");
        }
    }

    #[test]
    fn ignore_eos_false_samples_highest_eog_token() {
        let logits = [0.5f32, 1.0, 9.0, 2.0];
        let eog_ids = [2usize];
        let masked = apply_eog_mask(&logits, false, &eog_ids);
        assert!(matches!(masked, std::borrow::Cow::Borrowed(_)));
        assert_eq!(campiona_tagli(&masked, 0.0, 7, 0, Tagli::default()).unwrap().0, 2);
        assert_eq!(
            campiona_tagli(&masked, 0.8, 7, 0, Tagli { top_p: 0.9, top_k: 2 }).unwrap().0,
            2
        );
    }

    #[test]
    fn ignore_eos_true_masks_eog_for_greedy_and_sampled_draws() {
        let logits = [0.5f32, 1.0, 9.0, 4.0, 3.5];
        let eog_ids = [2usize];
        let masked = apply_eog_mask(&logits, true, &eog_ids);
        assert!(matches!(masked, std::borrow::Cow::Owned(_)));
        assert_eq!(masked[2], f32::NEG_INFINITY);

        // Greedy selects the highest non-EOG token (index 3).
        assert_eq!(campiona_tagli(&masked, 0.0, 7, 0, Tagli::default()).unwrap().0, 3);

        // Positive temperature with top_k and top_p never selects the EOG token.
        for step in 0..200u32 {
            let (tok, _) = campiona_tagli(&masked, 1.0, 13, step, Tagli { top_p: 0.9, top_k: 3 }).unwrap();
            assert_ne!(tok, 2, "step {step} sampled masked EOG token");
        }
        // top_k = 1 picks the best remaining token rather than EOG.
        assert_eq!(campiona_tagli(&masked, 1.0, 13, 0, Tagli { top_p: 0.0, top_k: 1 }).unwrap().0, 3);

        // When every token is masked, sampling returns a clean row-validation error.
        let all_eog = [0usize, 1, 2, 3, 4];
        let empty = apply_eog_mask(&logits, true, &all_eog);
        assert!(campiona_tagli(&empty, 0.0, 7, 0, Tagli::default()).unwrap_err().contains("invalid logit row"));
        assert!(campiona_tagli(&empty, 0.8, 7, 0, Tagli::default()).unwrap_err().contains("invalid logit row"));
    }

    #[test]
    fn ignore_eos_true_keeps_draft_token_and_acceptance_alive() {
        let logits = [0.2f32, 8.0, 5.0, 4.5];
        let eog_ids = [1usize];
        let greedy = SamplingParams { temperature: 0.0, root_seed: 9, cutoffs: Tagli::default(), ignore_eos: true };
        let sampled = SamplingParams {
            temperature: 0.9,
            root_seed: 9,
            cutoffs: Tagli { top_p: 0.95, top_k: 2 },
            ignore_eos: true,
        };

        assert_eq!(select_draft_token(Some(&greedy), &logits, 4, &eog_ids).unwrap(), 2);
        for step in 0..100u32 {
            let drafted = select_draft_token(Some(&sampled), &logits, step, &eog_ids).unwrap();
            assert_ne!(drafted, 1, "step {step} drafted masked EOG token");
        }
        let all_eog = [0usize, 1, 2, 3];
        assert!(select_draft_token(Some(&greedy), &logits, 4, &all_eog).unwrap_err().contains("invalid logit row"));

        // With ignore_eos disabled, acceptance stops at the first EOG token.
        let sampled_tokens = [1i32, 2, 3];
        let draft_inputs = [0i32, 1, 2];
        let is_eog = |t: i32| eog_ids.contains(&(t as usize));
        assert_eq!(crate::draft::accepted_rows(&sampled_tokens, &draft_inputs, is_eog), 1);
        // With ignore_eos enabled, acceptance does not stop early on EOG.
        assert_eq!(crate::draft::accepted_rows(&sampled_tokens, &draft_inputs, |t| !greedy.ignore_eos && is_eog(t)), 3);
    }

    /// Cost of one row with top_p and no top_k on a large vocabulary. Run in
    /// release mode: cargo test --release -- --ignored nucleus_benchmark
    #[test]
    #[ignore]
    fn nucleus_benchmark() {
        use std::time::Instant;
        const VOCAB: usize = 248_320;
        let tagli = Tagli { top_p: 0.9, top_k: 0 };
        let mut st = 1u64;
        let mut unit = || (splitmix64(&mut st) >> 40) as f32 / (1u64 << 24) as f32;
        // A model's row has a few likely tokens over a long low tail. The other
        // two shapes grow the nucleus to thousands and to most of the vocabulary.
        let peaked: Vec<f32> = (0..VOCAB).map(|i| unit() * 8.0 - 4.0 + if i % 9973 == 5 { 14.0 } else { 0.0 }).collect();
        let wide: Vec<f32> = (0..VOCAB).map(|_| unit() * 20.0 - 10.0).collect();
        let flat: Vec<f32> = (0..VOCAB).map(|_| unit() * 0.1).collect();
        for (name, l) in [("peaked", &peaked), ("wide", &wide), ("flat", &flat)] {
            for temp in [0.7f32, 1.0] {
                const ROUNDS: u32 = 50;
                let t0 = Instant::now();
                for step in 0..ROUNDS {
                    std::hint::black_box(campiona_tagli(std::hint::black_box(l), temp, 3, step, tagli).unwrap());
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / ROUNDS as f64;
                println!("{name:6} T={temp:.1} top_p=0.9: nucleus {} tokens, {ms:.6} ms per row", survivors_of(l, temp, tagli).len());
                if !cfg!(debug_assertions) {
                    assert!(ms <= 3.0, "{name}: {ms:.6} ms per row");
                }
            }
        }
    }
}
