//! Expert CPU offload configuration and tensor override pattern builders.

/// Controls which trunk layers have their routed MoE expert tensors placed in host RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertsCpuOffload {
    #[default]
    None,
    /// Offload routed MoE experts across all trunk layers of this stage (excludes MTP).
    AllTrunk,
    /// Offload routed MoE experts only for trunk layers in the half-open interval [start, end).
    LayerRange { start: u32, end: u32 },
}

/// Configuration for llama.cpp's shared VRAM MoE expert cache across context groups.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoeCacheConfig {
    /// Shared VRAM budget in MiB (0 disables the dynamic MoE cache).
    pub size_mib: u32,
    /// Fraction [0.0, 1.0] of cache misses computed on CPU instead of uploaded over PCIe.
    pub cpu_share: f32,
    /// Stream cold routed experts from disk via direct I/O through a bounded RAM tier.
    pub ssd_streaming: bool,
    /// RAM tier budget in MiB used when `ssd_streaming` is enabled (0 disables the RAM tier).
    pub ram_size_mib: u32,
}

/// Parse `--moe-cache-cpu-share`, accepting finite values in `[0.0, 1.0]`.
pub fn parse_moe_cache_cpu_share(val: &str) -> Result<f32, String> {
    let share: f32 = val
        .parse()
        .map_err(|_| format!("invalid --moe-cache-cpu-share value \"{val}\": expected a number in [0.0, 1.0]"))?;
    if !share.is_finite() || !(0.0..=1.0).contains(&share) {
        return Err(format!(
            "invalid --moe-cache-cpu-share value \"{val}\": must be finite and in [0.0, 1.0]"
        ));
    }
    Ok(share)
}

/// Validate 3-tier MoE cache (`VRAM -> RAM -> NVMe O_DIRECT`) against CPU offload policy:
/// `--ssd-streaming` requires offload + positive VRAM/RAM budgets; `cpu_share` requires positive VRAM cache.
pub fn validate_moe_cache(cfg: MoeCacheConfig, offload: ExpertsCpuOffload) -> Result<(), String> {
    if !cfg.cpu_share.is_finite() || !(0.0..=1.0).contains(&cfg.cpu_share) {
        return Err(format!(
            "invalid moe_cache cpu_share {}: must be finite and in [0.0, 1.0]",
            cfg.cpu_share
        ));
    }
    if cfg.ssd_streaming {
        if offload == ExpertsCpuOffload::None {
            return Err(
                "--ssd-streaming requires --offload-experts-cpu or --offload-experts-cpu-layers"
                    .into(),
            );
        }
        if cfg.size_mib == 0 {
            return Err("--ssd-streaming requires a positive --moe-cache-mib".into());
        }
        if cfg.ram_size_mib == 0 {
            return Err("--ssd-streaming requires a positive --ram-expert-cache-mib".into());
        }
    } else if cfg.ram_size_mib > 0 {
        return Err("--ram-expert-cache-mib requires --ssd-streaming".into());
    }
    if cfg.size_mib == 0 && cfg.cpu_share > 0.0 {
        return Err("--moe-cache-cpu-share requires a positive --moe-cache-mib".into());
    }
    if cfg.size_mib > 0 && offload == ExpertsCpuOffload::None {
        return Err(
            "--moe-cache-mib requires --offload-experts-cpu or --offload-experts-cpu-layers".into(),
        );
    }
    Ok(())
}

/// Parse a half-open layer range formatted as `"START-END"` where `start < end`.
pub fn parse_layer_range_arg(val: &str) -> Result<(u32, u32), String> {
    if val.is_empty() {
        return Err("invalid layer range \"\": expected START-END".into());
    }
    let Some((start_str, end_str)) = val.split_once('-') else {
        return Err(format!("invalid layer range \"{val}\": expected START-END"));
    };
    if end_str.contains('-') {
        return Err(format!(
            "invalid layer range \"{val}\": expected a single '-' separator"
        ));
    }
    if start_str.is_empty() || end_str.is_empty() {
        return Err(format!("invalid layer range \"{val}\": expected START-END"));
    }
    if !start_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid layer range \"{val}\": invalid start layer \"{start_str}\""
        ));
    }
    if !end_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid layer range \"{val}\": invalid end layer \"{end_str}\""
        ));
    }
    let start: u32 = start_str
        .parse()
        .map_err(|_| format!("invalid layer range \"{val}\": invalid start layer \"{start_str}\""))?;
    let end: u32 = end_str
        .parse()
        .map_err(|_| format!("invalid layer range \"{val}\": invalid end layer \"{end_str}\""))?;
    if start >= end {
        return Err(format!(
            "invalid layer range [{start}, {end}): start must be < end"
        ));
    }
    Ok((start, end))
}

/// Build routed-expert regex (`blk.<L>.ffn_*_exps`); excludes `shexp` and MTP layers beyond `trunk_n_layer`.
pub fn build_experts_cpu_override_pattern(
    offload: ExpertsCpuOffload,
    trunk_n_layer: Option<u32>,
) -> Result<Option<String>, String> {
    match offload {
        ExpertsCpuOffload::None => Ok(None),
        ExpertsCpuOffload::AllTrunk => match trunk_n_layer {
            Some(0) => Ok(None),
            Some(n) => build_experts_cpu_override_pattern(
                ExpertsCpuOffload::LayerRange { start: 0, end: n },
                trunk_n_layer,
            ),
            None => Ok(Some(r"^blk\.[0-9]+\.ffn_.*_exps(?:\.|$)".to_string())),
        },
        ExpertsCpuOffload::LayerRange { start, end } => {
            if start >= end {
                return Err(format!(
                    "invalid offload layer range [{start}, {end}): start must be < end"
                ));
            }
            if let Some(n) = trunk_n_layer {
                if end > n {
                    return Err(format!(
                        "offload layer range [{start}, {end}) exceeds trunk layers {n}"
                    ));
                }
            }
            let alts = (start..end)
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join("|");
            Ok(Some(format!(r"^blk\.(?:{alts})\.ffn_.*_exps(?:\.|$)")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lightweight matcher covering the exact syntax emitted by `build_experts_cpu_override_pattern`
    /// without pulling in an extra regex dependency.
    fn matches_emitted_pattern(pattern: &str, name: &str) -> bool {
        let Some(rest) = pattern.strip_prefix(r"^blk\.") else {
            return false;
        };
        let Some((layer_spec, suffix)) = rest.split_once(r"\.ffn_.*_exps(?:\.|$)") else {
            return false;
        };
        if !suffix.is_empty() {
            return false;
        }
        let Some(after_blk) = name.strip_prefix("blk.") else {
            return false;
        };
        let Some((layer_str, after_layer)) = after_blk.split_once(".ffn_") else {
            return false;
        };
        let layer_matches = if layer_spec == "[0-9]+" {
            !layer_str.is_empty() && layer_str.bytes().all(|b| b.is_ascii_digit())
        } else if let Some(inner) = layer_spec.strip_prefix("(?:").and_then(|s| s.strip_suffix(')'))
        {
            inner.split('|').any(|alt| alt == layer_str)
        } else {
            false
        };
        if !layer_matches {
            return false;
        }
        if let Some(pos) = after_layer.find("_exps") {
            let tail = &after_layer[pos + "_exps".len()..];
            tail.is_empty() || tail.starts_with('.')
        } else {
            false
        }
    }

    #[test]
    fn parse_layer_range_accepts_valid_ranges() {
        assert_eq!(parse_layer_range_arg("0-1"), Ok((0, 1)));
        assert_eq!(parse_layer_range_arg("24-40"), Ok((24, 40)));
    }

    #[test]
    fn parse_layer_range_rejects_invalid_inputs() {
        for bad in [
            "",
            "24-24",
            "40-24",
            "24",
            "-1-5",
            "1--5",
            "-5",
            "5-",
            "+1-5",
            "a-b",
            "1-2-3",
            " 1-2",
            "1-2 ",
            "4294967296-4294967297",
        ] {
            assert!(
                parse_layer_range_arg(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn build_pattern_none_returns_none() {
        assert_eq!(
            build_experts_cpu_override_pattern(ExpertsCpuOffload::None, None),
            Ok(None)
        );
        assert_eq!(
            build_experts_cpu_override_pattern(ExpertsCpuOffload::None, Some(60)),
            Ok(None)
        );
    }

    #[test]
    fn build_pattern_all_trunk_handles_known_and_unknown_depth() {
        assert_eq!(
            build_experts_cpu_override_pattern(ExpertsCpuOffload::AllTrunk, None),
            Ok(Some(r"^blk\.[0-9]+\.ffn_.*_exps(?:\.|$)".to_string()))
        );
        assert_eq!(
            build_experts_cpu_override_pattern(ExpertsCpuOffload::AllTrunk, Some(0)),
            Ok(None)
        );
        assert_eq!(
            build_experts_cpu_override_pattern(ExpertsCpuOffload::AllTrunk, Some(4)),
            Ok(Some(r"^blk\.(?:0|1|2|3)\.ffn_.*_exps(?:\.|$)".to_string()))
        );
    }

    #[test]
    fn build_pattern_layer_range_validates_bounds() {
        assert_eq!(
            build_experts_cpu_override_pattern(
                ExpertsCpuOffload::LayerRange { start: 2, end: 5 },
                None
            ),
            Ok(Some(r"^blk\.(?:2|3|4)\.ffn_.*_exps(?:\.|$)".to_string()))
        );
        assert_eq!(
            build_experts_cpu_override_pattern(
                ExpertsCpuOffload::LayerRange { start: 2, end: 5 },
                Some(5)
            ),
            Ok(Some(r"^blk\.(?:2|3|4)\.ffn_.*_exps(?:\.|$)".to_string()))
        );

        let eq_err = build_experts_cpu_override_pattern(
            ExpertsCpuOffload::LayerRange { start: 4, end: 4 },
            Some(8),
        )
        .unwrap_err();
        assert!(eq_err.contains("start must be < end"), "{eq_err}");

        let rev_err = build_experts_cpu_override_pattern(
            ExpertsCpuOffload::LayerRange { start: 6, end: 4 },
            Some(8),
        )
        .unwrap_err();
        assert!(rev_err.contains("start must be < end"), "{rev_err}");

        let oob_err = build_experts_cpu_override_pattern(
            ExpertsCpuOffload::LayerRange { start: 2, end: 6 },
            Some(5),
        )
        .unwrap_err();
        assert!(oob_err.contains("exceeds trunk layers 5"), "{oob_err}");
    }

    #[test]
    fn emitted_patterns_match_only_target_expert_tensors() {
        let trunk = build_experts_cpu_override_pattern(ExpertsCpuOffload::AllTrunk, Some(4))
            .unwrap()
            .unwrap();
        assert!(matches_emitted_pattern(&trunk, "blk.0.ffn_gate_exps.weight"));
        assert!(matches_emitted_pattern(&trunk, "blk.3.ffn_down_exps"));
        assert!(!matches_emitted_pattern(&trunk, "blk.4.ffn_gate_exps.weight"));
        assert!(!matches_emitted_pattern(&trunk, "blk.10.ffn_up_exps.weight"));
        assert!(!matches_emitted_pattern(&trunk, "blk.2.ffn_gate_shexp.weight"));
        assert!(!matches_emitted_pattern(&trunk, "blk.2.attn_q.weight"));
        assert!(!matches_emitted_pattern(&trunk, "blk.2.ffn_gate_exps_extra.weight"));

        let range = build_experts_cpu_override_pattern(
            ExpertsCpuOffload::LayerRange { start: 2, end: 4 },
            Some(8),
        )
        .unwrap()
        .unwrap();
        assert!(!matches_emitted_pattern(&range, "blk.1.ffn_gate_exps.weight"));
        assert!(matches_emitted_pattern(&range, "blk.2.ffn_gate_exps.weight"));
        assert!(matches_emitted_pattern(&range, "blk.3.ffn_up_exps.weight"));
        assert!(!matches_emitted_pattern(&range, "blk.4.ffn_gate_exps.weight"));
        assert!(!matches_emitted_pattern(&range, "blk.20.ffn_gate_exps.weight"));

        let wildcard = build_experts_cpu_override_pattern(ExpertsCpuOffload::AllTrunk, None)
            .unwrap()
            .unwrap();
        assert!(matches_emitted_pattern(&wildcard, "blk.59.ffn_down_exps.weight"));
        assert!(!matches_emitted_pattern(&wildcard, "token_embd.weight"));
        assert!(!matches_emitted_pattern(&wildcard, "blk.x.ffn_down_exps.weight"));
    }

    #[test]
    fn parse_moe_cache_cpu_share_accepts_unit_interval() {
        assert_eq!(parse_moe_cache_cpu_share("0"), Ok(0.0));
        assert_eq!(parse_moe_cache_cpu_share("0.0"), Ok(0.0));
        assert_eq!(parse_moe_cache_cpu_share("0.75"), Ok(0.75));
        assert_eq!(parse_moe_cache_cpu_share("1"), Ok(1.0));
        assert_eq!(parse_moe_cache_cpu_share("1.0"), Ok(1.0));
    }

    #[test]
    fn parse_moe_cache_cpu_share_rejects_invalid_values() {
        for bad in ["", "abc", "-0.1", "1.01", "NaN", "nan", "inf", "-inf"] {
            assert!(
                parse_moe_cache_cpu_share(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn validate_moe_cache_checks_invariants() {
        let disabled = MoeCacheConfig::default();
        assert_eq!(validate_moe_cache(disabled, ExpertsCpuOffload::None), Ok(()));
        assert_eq!(validate_moe_cache(disabled, ExpertsCpuOffload::AllTrunk), Ok(()));

        let enabled = MoeCacheConfig {
            size_mib: 2048,
            cpu_share: 0.75,
            ..Default::default()
        };
        assert_eq!(validate_moe_cache(enabled, ExpertsCpuOffload::AllTrunk), Ok(()));
        assert_eq!(
            validate_moe_cache(
                enabled,
                ExpertsCpuOffload::LayerRange { start: 10, end: 20 }
            ),
            Ok(())
        );

        let no_offload_err = validate_moe_cache(enabled, ExpertsCpuOffload::None).unwrap_err();
        assert!(
            no_offload_err.contains("--moe-cache-mib requires --offload-experts-cpu"),
            "{no_offload_err}"
        );

        let no_size_err = validate_moe_cache(
            MoeCacheConfig {
                size_mib: 0,
                cpu_share: 0.5,
                ..Default::default()
            },
            ExpertsCpuOffload::AllTrunk,
        )
        .unwrap_err();
        assert!(
            no_size_err.contains("--moe-cache-cpu-share requires a positive --moe-cache-mib"),
            "{no_size_err}"
        );

        for bad_share in [-0.1, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = validate_moe_cache(
                MoeCacheConfig {
                    size_mib: 512,
                    cpu_share: bad_share,
                    ..Default::default()
                },
                ExpertsCpuOffload::AllTrunk,
            )
            .unwrap_err();
            assert!(err.contains("cpu_share"), "unexpected err for {bad_share}: {err}");
        }
    }

    #[test]
    fn validate_moe_cache_checks_ssd_streaming_invariants() {
        let valid_ssd = MoeCacheConfig {
            size_mib: 2048,
            cpu_share: 0.25,
            ssd_streaming: true,
            ram_size_mib: 8192,
        };
        assert_eq!(
            validate_moe_cache(valid_ssd, ExpertsCpuOffload::AllTrunk),
            Ok(())
        );
        assert_eq!(
            validate_moe_cache(
                MoeCacheConfig {
                    cpu_share: 0.0,
                    ..valid_ssd
                },
                ExpertsCpuOffload::LayerRange { start: 4, end: 16 }
            ),
            Ok(())
        );

        let no_offload = validate_moe_cache(valid_ssd, ExpertsCpuOffload::None).unwrap_err();
        assert_eq!(
            no_offload,
            "--ssd-streaming requires --offload-experts-cpu or --offload-experts-cpu-layers"
        );

        let no_vram = validate_moe_cache(
            MoeCacheConfig {
                size_mib: 0,
                ..valid_ssd
            },
            ExpertsCpuOffload::AllTrunk,
        )
        .unwrap_err();
        assert_eq!(
            no_vram,
            "--ssd-streaming requires a positive --moe-cache-mib"
        );

        let no_ram = validate_moe_cache(
            MoeCacheConfig {
                ram_size_mib: 0,
                ..valid_ssd
            },
            ExpertsCpuOffload::AllTrunk,
        )
        .unwrap_err();
        assert_eq!(
            no_ram,
            "--ssd-streaming requires a positive --ram-expert-cache-mib"
        );

        let ram_without_ssd = validate_moe_cache(
            MoeCacheConfig {
                size_mib: 2048,
                cpu_share: 0.0,
                ssd_streaming: false,
                ram_size_mib: 4096,
            },
            ExpertsCpuOffload::AllTrunk,
        )
        .unwrap_err();
        assert_eq!(
            ram_without_ssd,
            "--ram-expert-cache-mib requires --ssd-streaming"
        );

        let ram_only = validate_moe_cache(
            MoeCacheConfig {
                size_mib: 0,
                cpu_share: 0.0,
                ssd_streaming: false,
                ram_size_mib: 4096,
            },
            ExpertsCpuOffload::None,
        )
        .unwrap_err();
        assert_eq!(ram_only, "--ram-expert-cache-mib requires --ssd-streaming");
    }
}
