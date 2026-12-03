use super::*;

const BASE: &str = "qwen3.8-flash-next";
const ALIAS_256K: &str = "qwen3.8-flash-next-256k";
const ALIAS_512K: &str = "qwen3.8-flash-next-512k";
const ALIAS_1M: &str = "qwen3.8-flash-next-1M";

fn native() -> RouteCapabilities {
    RouteCapabilities {
        base_context_limit: 1024,
        rope_scales: vec![RopeScale::X1],
        qualified_aliases: vec![],
    }
}

// Synthetic capabilities exercise resolution only; they don't qualify a backend.
fn alias_fixture(operator_limit: usize) -> OperatorPolicy {
    use ContextAlias::*;
    use RopeScale::*;
    OperatorPolicy::new(
        BASE,
        operator_limit,
        RouteCapabilities {
            base_context_limit: 262_144,
            rope_scales: vec![X1, X2, X4],
            qualified_aliases: vec![
                (K256, X1),
                (K512, X1),
                (K512, X2),
                (M1, X1),
                (M1, X2),
                (M1, X4),
            ],
        },
    )
    .unwrap()
}

#[test]
fn native_base_remains_lossless_and_checks_rendered_prompt_plus_output() {
    let policy = OperatorPolicy::new(BASE, 1024, native()).unwrap();
    let resolved = policy.resolve(BASE, None, None).unwrap();
    assert_eq!(resolved.context_limit(), 1024);
    assert_eq!(resolved.rope_scale(), RopeScale::X1);
    assert_eq!(policy.resolve(BASE, None, Some("lossless")), Ok(resolved));
    assert_eq!(resolved.check_budget(54, 256), Ok(()));
    assert_eq!(resolved.check_budget(54, 970), Ok(()));
    assert_eq!(
        resolved.check_budget(54, 971),
        Err(ProfileError::TokenBudgetExceeded {
            required: 1025,
            limit: 1024
        })
    );
    let smaller = policy.resolve(BASE, Some(256), None).unwrap();
    assert_eq!(
        smaller.check_budget(54, 256),
        Err(ProfileError::TokenBudgetExceeded {
            required: 310,
            limit: 256
        })
    );
}

#[test]
fn native_base_does_not_advertise_any_suffix_even_for_short_requests() {
    let policy = OperatorPolicy::new(BASE, 1024, native()).unwrap();
    for (name, alias) in [
        (ALIAS_256K, ContextAlias::K256),
        (ALIAS_512K, ContextAlias::K512),
        (ALIAS_1M, ContextAlias::M1),
    ] {
        assert_eq!(
            policy.resolve(name, Some(64), None),
            Err(ProfileError::UnqualifiedAlias { alias })
        );
    }
    for unknown in [
        "other-256k",
        "qwen3.8-flash-next-1m",
        "qwen3.8-flash-next-1M-256k",
    ] {
        assert_eq!(
            policy.resolve(unknown, None, None),
            Err(ProfileError::UnknownModel)
        );
    }
}

#[test]
fn explicit_cap_picks_scale_at_binary_context_boundaries() {
    use RopeScale::*;
    let policy = alias_fixture(1_048_576);
    for (limit, scale) in [
        (1, X1),
        (262_143, X1),
        (262_144, X1), // Qualified 1M alias capped at 256K.
        (262_145, X2),
        (524_287, X2),
        (524_288, X2),
        (524_289, X4),
        (1_048_575, X4),
        (1_048_576, X4),
    ] {
        let resolved = policy.resolve(ALIAS_1M, Some(limit), None).unwrap();
        assert_eq!(resolved.context_limit(), limit);
        assert_eq!(resolved.rope_scale(), scale, "ceiling {limit}");
        assert_eq!(resolved.check_budget(limit - 1, 1), Ok(()));
        assert_eq!(
            resolved.check_budget(limit, 1),
            Err(ProfileError::TokenBudgetExceeded {
                required: limit + 1,
                limit
            })
        );
    }
    assert_eq!(
        policy.resolve(ALIAS_1M, Some(1_048_577), None),
        Err(ProfileError::ContextLimitExceeded {
            requested: 1_048_577,
            limit: 1_048_576
        })
    );
}

#[test]
fn named_context_limit_applies_when_omitted_and_rejects_larger_explicit_caps() {
    use RopeScale::*;
    let policy = alias_fixture(1_048_576);
    for (model, limit, scale) in [
        (BASE, 262_144, X1),
        (ALIAS_256K, 262_144, X1),
        (ALIAS_512K, 524_288, X2),
        (ALIAS_1M, 1_048_576, X4),
    ] {
        let resolved = policy.resolve(model, None, None).unwrap();
        assert_eq!(resolved.context_limit(), limit);
        assert_eq!(resolved.rope_scale(), scale);
        assert_eq!(resolved.check_budget(54, 10), Ok(())); // Short usage doesn't set RoPE.
        assert_eq!(
            policy.resolve(model, Some(limit + 1), None),
            Err(ProfileError::ContextLimitExceeded {
                requested: limit + 1,
                limit
            })
        );
    }
}

#[test]
fn operator_limit_caps_default_without_clamping_an_explicit_request() {
    let policy = alias_fixture(300_000);
    let resolved = policy.resolve(ALIAS_1M, None, None).unwrap();
    assert_eq!(resolved.context_limit(), 300_000);
    assert_eq!(resolved.rope_scale(), RopeScale::X2);
    assert_eq!(
        policy.resolve(ALIAS_512K, Some(300_000), None),
        Ok(resolved)
    );
    assert_eq!(
        policy.resolve(ALIAS_1M, Some(300_001), None),
        Err(ProfileError::ContextLimitExceeded {
            requested: 300_001,
            limit: 300_000
        })
    );
    assert_eq!(
        policy
            .resolve(ALIAS_256K, None, None)
            .unwrap()
            .context_limit(),
        262_144
    );
}

#[test]
fn a_scale_must_be_supported_and_qualified_for_the_selected_alias() {
    use ContextAlias::*;
    use RopeScale::*;
    let policy = OperatorPolicy::new(
        BASE,
        1_048_576,
        RouteCapabilities {
            base_context_limit: 1024,
            rope_scales: vec![X1, X4],
            qualified_aliases: vec![(K256, X1), (M1, X4)],
        },
    )
    .unwrap();
    assert_eq!(
        policy.resolve(BASE, None, None).unwrap().context_limit(),
        1024
    );
    assert_eq!(
        policy
            .resolve(ALIAS_256K, None, None)
            .unwrap()
            .context_limit(),
        262_144
    );
    assert_eq!(
        policy.resolve(ALIAS_1M, None, None).unwrap().rope_scale(),
        X4
    );
    assert_eq!(
        policy.resolve(ALIAS_1M, Some(262_145), None),
        Err(ProfileError::UnsupportedRopeScale { scale: X2 })
    );
    assert_eq!(
        policy.resolve(ALIAS_1M, Some(256), None),
        Err(ProfileError::UnqualifiedAlias { alias: M1 })
    );
}

#[test]
fn zero_and_overflow_are_rejected() {
    let policy = OperatorPolicy::new(BASE, 1024, native()).unwrap();
    assert_eq!(
        policy.resolve(BASE, Some(0), None),
        Err(ProfileError::InvalidContextLimit)
    );
    let resolved = policy.resolve(BASE, None, None).unwrap();
    assert_eq!(resolved.check_budget(54, 0), Err(ProfileError::ZeroOutput));
    assert_eq!(
        resolved.check_budget(usize::MAX, 1),
        Err(ProfileError::TokenCountOverflow)
    );
    assert_eq!(
        resolved.check_budget(1, usize::MAX),
        Err(ProfileError::TokenCountOverflow)
    );
}

#[test]
fn non_lossless_quality_does_not_fall_back() {
    let policy = OperatorPolicy::new(BASE, 1024, native()).unwrap();
    for quality in ["lossy", "quality", "performance", "extra_performance", ""] {
        assert_eq!(
            policy.resolve(BASE, None, Some(quality)),
            Err(ProfileError::UnsupportedQuality)
        );
    }
}

#[test]
fn operator_configuration_is_bounded_by_route_capabilities() {
    for cap in [0, 1025, 1_048_577] {
        assert_eq!(
            OperatorPolicy::new(BASE, cap, native()).unwrap_err(),
            PolicyError::InvalidOperatorContextLimit { max_context: 1024 }
        );
    }
    assert_eq!(
        OperatorPolicy::new("", 1024, native()).unwrap_err(),
        PolicyError::EmptyModel
    );
    for base_context_limit in [0, 262_145] {
        let caps = RouteCapabilities {
            base_context_limit,
            ..native()
        };
        assert_eq!(
            OperatorPolicy::new(BASE, 1024, caps).unwrap_err(),
            PolicyError::InvalidBaseContextLimit
        );
    }
    let caps = RouteCapabilities {
        rope_scales: vec![RopeScale::X2],
        ..native()
    };
    assert_eq!(
        OperatorPolicy::new(BASE, 1024, caps).unwrap_err(),
        PolicyError::MissingNativeScale
    );
    let caps = RouteCapabilities {
        qualified_aliases: vec![(ContextAlias::M1, RopeScale::X1)],
        ..native()
    };
    assert_eq!(
        OperatorPolicy::new(BASE, 262_145, caps).unwrap_err(),
        PolicyError::InvalidOperatorContextLimit {
            max_context: 262_144
        }
    );
}

#[test]
fn alias_qualification_cannot_claim_an_invalid_or_unsupported_scale() {
    for (alias, scale) in [
        (ContextAlias::K256, RopeScale::X2), // Supported globally, outside this alias's ceiling.
        (ContextAlias::M1, RopeScale::X4),   // Within alias ceiling, absent from route support.
    ] {
        let caps = RouteCapabilities {
            rope_scales: vec![RopeScale::X1, RopeScale::X2],
            qualified_aliases: vec![(alias, scale)],
            ..native()
        };
        assert_eq!(
            OperatorPolicy::new(BASE, 1024, caps).unwrap_err(),
            PolicyError::InvalidAliasCapability { alias, scale }
        );
    }
}

// PRO-07: synthetic adapter policies exercise selector resolution only. They
// are not runtime qualification, and no overlay is read, hashed or executed.
const DIGEST: [u8; 32] = [0xa5; 32];
const HEX: &str = "a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5";

fn looped_fixture() -> LoopedAdapterPolicy {
    LoopedAdapterPolicy::new(DIGEST, 2, 8, vec![1, 2, 3]).expect("the adapter policy is valid")
}

#[test]
fn looped_selector_adds_the_plan_to_the_same_base_resolution() {
    let policy = alias_fixture(1_048_576);
    let adapter = looped_fixture();
    let base = policy.resolve(BASE, None, None).unwrap();
    assert_eq!(base.looped(), None);
    assert_eq!(
        policy.resolve_looped(BASE, None, None, Some(&adapter)),
        Ok(base)
    );

    for (name, passes) in [
        (format!("{BASE}:looped"), 2),
        (format!("{BASE}:looped:t1"), 1),
        (format!("{BASE}:looped:t3"), 3),
        (format!("{ALIAS_1M}:looped:t2"), 2),
    ] {
        let resolved = policy
            .resolve_looped(&name, None, Some("lossless"), Some(&adapter))
            .unwrap();
        let plan = resolved.looped().expect("the selector selects a plan");
        assert_eq!(plan.passes(), passes, "{name}");
        assert_eq!(plan.digest(), DIGEST, "{name}");
        let plain = policy
            .resolve(name.split(":looped").next().unwrap(), None, None)
            .unwrap();
        assert_eq!(resolved.context_limit(), plain.context_limit(), "{name}");
        assert_eq!(resolved.rope_scale(), plain.rope_scale(), "{name}");
        assert_eq!(resolved.check_budget(54, 256), plain.check_budget(54, 256));
    }
}

#[test]
fn looped_selector_preserves_a_tagged_base_id() {
    let policy = OperatorPolicy::new("team/model:v2", 1024, native()).unwrap();
    let adapter = looped_fixture();
    assert_eq!(
        policy.resolve_looped("team/model:v2", None, None, Some(&adapter)),
        policy
            .resolve("team/model:v2", None, None)
            .map_err(Into::into),
    );
    let plan = policy
        .resolve_looped("team/model:v2:looped:t3", None, None, Some(&adapter))
        .unwrap()
        .looped()
        .unwrap();
    assert_eq!((plan.digest(), plan.passes()), (DIGEST, 3));
}

#[test]
fn malformed_looped_selectors_are_rejected_instead_of_resolving_a_base() {
    let policy = alias_fixture(1_048_576);
    let adapter = looped_fixture();
    for name in [
        format!("{BASE}:looped:"),
        format!("{BASE}:looped:t"),
        format!("{BASE}:looped:t01"),
        format!("{BASE}:looped:t+1"),
        format!("{BASE}:looped:t-1"),
        format!("{BASE}:looped:t2x"),
        format!("{BASE}:looped:t2:3"),
        format!("{BASE}:looped:looped"),
        format!("{BASE}::t1"),
        format!("{BASE}:"),
        ":looped".to_owned(),
    ] {
        assert_eq!(
            policy.resolve_looped(&name, None, None, Some(&adapter)),
            Err(LoopedError::InvalidSelector),
            "{name}"
        );
    }
}

#[test]
fn looped_passes_must_be_configured_qualified_and_in_range() {
    let policy = alias_fixture(1_048_576);
    let adapter = looped_fixture();
    for (name, error) in [
        (
            format!("{BASE}:looped:t0"),
            LoopedError::PassesOutOfRange {
                passes: Some(0),
                max: 8,
            },
        ),
        (
            format!("{BASE}:looped:t9"),
            LoopedError::PassesOutOfRange {
                passes: Some(9),
                max: 8,
            },
        ),
        (
            format!("{BASE}:looped:t4294967296"),
            LoopedError::PassesOutOfRange {
                passes: None,
                max: 8,
            },
        ),
        (format!("{BASE}:other"), LoopedError::UnknownAdapter),
        (
            format!("{BASE}:looped:t4"),
            LoopedError::UnqualifiedPasses { passes: 4 },
        ),
        (
            format!("{BASE}:looped:t8"),
            LoopedError::UnqualifiedPasses { passes: 8 },
        ),
    ] {
        assert_eq!(
            policy.resolve_looped(&name, None, None, Some(&adapter)),
            Err(error),
            "{name}"
        );
    }
    assert_eq!(
        policy.resolve_looped(&format!("{BASE}:looped"), None, None, None),
        Err(LoopedError::UnknownAdapter)
    );

    // An omitted qualified list qualifies nothing, including the default.
    let unqualified =
        LoopedAdapterPolicy::new(DIGEST, 5, 8, Vec::new()).expect("the bounds are valid");
    assert_eq!(
        policy.resolve_looped(&format!("{BASE}:looped"), None, None, Some(&unqualified)),
        Err(LoopedError::UnqualifiedPasses { passes: 5 })
    );
    assert_eq!(
        policy.resolve_looped(&format!("{BASE}:looped:t2"), None, None, Some(&unqualified)),
        Err(LoopedError::UnqualifiedPasses { passes: 2 })
    );
}

#[test]
fn looped_resolution_keeps_its_base_failures_typed() {
    let policy = alias_fixture(1_048_576);
    let adapter = looped_fixture();
    for (name, context, quality, error) in [
        (
            "other:looped".to_owned(),
            None,
            None,
            ProfileError::UnknownModel,
        ),
        (
            format!("{BASE}:looped"),
            Some(0),
            None,
            ProfileError::InvalidContextLimit,
        ),
        (
            format!("{BASE}:looped:t2"),
            Some(1_048_577),
            None,
            ProfileError::ContextLimitExceeded {
                requested: 1_048_577,
                limit: 262_144,
            },
        ),
        (
            format!("{BASE}:looped"),
            None,
            Some("performance"),
            ProfileError::UnsupportedQuality,
        ),
    ] {
        let shown = format!("{error}");
        assert_eq!(
            policy.resolve_looped(&name, context, quality, Some(&adapter)),
            Err(LoopedError::Profile(error)),
            "{name}"
        );
        assert!(!shown.contains(HEX), "no digest reaches a message: {shown}");
    }
    assert_eq!(
        OperatorPolicy::new(BASE, 1024, native())
            .unwrap()
            .resolve_looped(&format!("{ALIAS_256K}:looped"), None, None, Some(&adapter)),
        Err(LoopedError::Profile(ProfileError::UnqualifiedAlias {
            alias: ContextAlias::K256
        }))
    );
}

#[test]
fn adapter_policy_rejects_bounds_and_lists_it_cannot_represent() {
    for (default, max, qualified, error) in [
        (
            2,
            0,
            vec![],
            PolicyError::InvalidPassBounds {
                default_passes: 2,
                max_passes: 0,
            },
        ),
        (
            0,
            8,
            vec![],
            PolicyError::InvalidPassBounds {
                default_passes: 0,
                max_passes: 8,
            },
        ),
        (
            9,
            8,
            vec![],
            PolicyError::InvalidPassBounds {
                default_passes: 9,
                max_passes: 8,
            },
        ),
        (
            2,
            8,
            vec![2, 1],
            PolicyError::InvalidQualifiedPasses { max_passes: 8 },
        ),
        (
            2,
            8,
            vec![2, 2],
            PolicyError::InvalidQualifiedPasses { max_passes: 8 },
        ),
        (
            2,
            8,
            vec![0, 1],
            PolicyError::InvalidQualifiedPasses { max_passes: 8 },
        ),
        (
            2,
            8,
            vec![8, 9],
            PolicyError::InvalidQualifiedPasses { max_passes: 8 },
        ),
    ] {
        assert_eq!(
            LoopedAdapterPolicy::new(DIGEST, default, max, qualified),
            Err(error)
        );
    }
    let too_many: Vec<u32> = (1..=(MAX_QUALIFIED_PASSES as u32 + 1)).collect();
    assert_eq!(
        LoopedAdapterPolicy::new(DIGEST, 2, 100, too_many),
        Err(PolicyError::TooManyQualifiedPasses {
            limit: MAX_QUALIFIED_PASSES
        })
    );

    let adapter = looped_fixture();
    assert_eq!(adapter.default_passes(), 2);
    assert_eq!(adapter.max_passes(), 8);
    assert_eq!(adapter.qualified_passes(), [1, 2, 3]);
    assert_eq!(adapter.digest(), DIGEST);
    let shown = format!("{adapter:?}");
    assert!(shown.contains("redacted"), "{shown}");
    assert!(!shown.contains("a5"), "the digest stays private: {shown}");
    let plan = LoopedPlan {
        digest: DIGEST,
        passes: 2,
    };
    let shown = format!("{plan:?} {plan:?}");
    assert!(!shown.contains("a5"), "the digest stays private: {shown}");
}
