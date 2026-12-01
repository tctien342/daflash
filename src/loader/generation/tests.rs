use super::*;
use crate::{
    cpu::tests::{fixture_config, fixture_weights},
    manifest::Value,
    model::QfnConfig,
    scheduler::CpuByteBudget,
    serving::session::{OwnedCpuSession, reduced::ReducedAdmission},
};
use std::{fs, path::PathBuf};

const MODEL: &str = "fixture-target";
const CANARY_ID: u32 = 0;
const HEAD: &str = "output.weight";

struct ReducedTarget {
    cfg: QfnConfig,
    weights: Arc<VerifiedShard>,
    state_budget: CpuByteBudget,
}

impl ReducedTarget {
    fn bind(shards: &[Arc<VerifiedShard>]) -> Result<Self, String> {
        let [primary, weights] = shards else {
            return Err("expected metadata and weights splits".into());
        };
        let Some(Value::Uint(context)) = primary.index().metadata.get("fixture.context") else {
            return Err("missing fixture geometry".into());
        };
        let mut cfg = fixture_config();
        cfg.context_length = *context;
        Ok(Self {
            cfg,
            weights: Arc::clone(weights),
            state_budget: CpuByteBudget::new(32 * 1024),
        })
    }
}

impl TargetBinding for ReducedTarget {
    type Session = OwnedCpuSession;

    fn native_context_limit(&self) -> u64 {
        self.cfg.context_length
    }

    fn vocabulary_size(&self) -> u64 {
        self.cfg.vocab_size
    }

    fn canary_token(&self) -> u32 {
        CANARY_ID
    }

    fn start(&self) -> Result<Self::Session, String> {
        // No reopening paths or substituting the original fixture weights. Use
        // precisely the verified weights held by the candidate snapshot.
        ReducedAdmission::reserve(self.cfg, Arc::clone(&self.weights), &self.state_budget)
            .map_err(|err| err.to_string())?
            .bind()
            .map_err(|err| err.to_string())
    }

    fn step(session: &mut Self::Session, id: u32) -> Result<Vec<f32>, String> {
        session.step(id).map_err(|err| err.to_string())
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("daflash-generation-{}-{seq}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create test fixture directory: {e}"),
            }
        }
    }

    fn paths(&self) -> [PathBuf; 2] {
        [self.0.join("primary.gguf"), self.0.join("weights.gguf")]
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy)]
enum Head {
    Normal,
    Scaled,
    NonFinite,
    Missing,
}

fn text(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn split_header(split: u16, count: u64, total: i32, context: u64) -> Vec<u8> {
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(count.to_le_bytes());
    header.extend((3 + u64::from(split == 0)).to_le_bytes());
    for (name, value) in [("split.no", split), ("split.count", 2)] {
        text(&mut header, name);
        header.extend(2_u32.to_le_bytes()); // UINT16
        header.extend(value.to_le_bytes());
    }
    text(&mut header, "split.tensors.count");
    header.extend(5_u32.to_le_bytes()); // INT32
    header.extend(total.to_le_bytes());
    if split == 0 {
        text(&mut header, "fixture.context");
        header.extend(10_u32.to_le_bytes()); // UINT64
        header.extend(context.to_le_bytes());
    }
    header
}

/// Reuse the real reduced graph's generated tensors, not its opened snapshot,
/// and encode two small local files (metadata-only followed by the weight split).
fn split(head: Head, context: u64) -> [Vec<u8>; 2] {
    let source = fixture_weights(&fixture_config());
    let include = |name: &str| {
        name != "test_bad_output.weight" && !(matches!(head, Head::Missing) && name == HEAD)
    };
    let count = source
        .index()
        .tensors
        .iter()
        .filter(|t| include(&t.name))
        .count();
    let mut header = split_header(1, count as u64, count as i32, context);
    let mut payload = Vec::new();
    for tensor in source.index().tensors.iter().filter(|t| include(&t.name)) {
        let view = source.tensor(&tensor.name).unwrap();
        payload.resize(payload.len().next_multiple_of(32), 0);
        text(&mut header, &tensor.name);
        header.extend((tensor.shape.len() as u32).to_le_bytes());
        for &dim in &tensor.shape {
            header.extend(dim.to_le_bytes());
        }
        header.extend(tensor.dtype.ggml().to_le_bytes());
        header.extend((payload.len() as u64).to_le_bytes());
        match (tensor.name.as_str(), head) {
            (HEAD, Head::NonFinite) => {
                for _ in view.bytes().chunks_exact(4) {
                    payload.extend(f32::NAN.to_le_bytes());
                }
            }
            (HEAD, Head::Scaled) => {
                for bytes in view.bytes().chunks_exact(4) {
                    payload
                        .extend((f32::from_le_bytes(bytes.try_into().unwrap()) * 2.).to_le_bytes());
                }
            }
            _ => payload.extend_from_slice(view.bytes()),
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(payload);
    [split_header(0, 0, count as i32, context), header]
}

fn write(paths: &[PathBuf; 2], contents: &[Vec<u8>; 2]) {
    for (path, data) in paths.iter().zip(contents) {
        fs::write(path, data).unwrap();
    }
}

fn specs<'a>(paths: &'a [PathBuf; 2], contents: &[Vec<u8>; 2]) -> [ShardSpec<'a>; 2] {
    std::array::from_fn(|i| ShardSpec {
        path: &paths[i],
        bytes: contents[i].len() as u64,
        digest: Sha256::digest(&contents[i]).into(),
    })
}

fn publish(
    generations: &mut Generations<ReducedTarget>,
    manifest: &Manifest<'_>,
    context: usize,
) -> Result<(), Error> {
    generations.replace_target(
        manifest.binding()?.0,
        manifest,
        MODEL,
        context,
        ReducedTarget::bind,
    )
}

fn used(generations: &Generations<ReducedTarget>) -> u64 {
    generations.used.load(Ordering::Relaxed)
}

#[test]
fn canary_failure_is_atomic_and_old_consumers_keep_old_graph_and_bytes() {
    let scratch = Scratch::new();
    let paths = scratch.paths();
    let good = split(Head::Normal, 4);
    let bad = split(Head::NonFinite, 4);
    let next = split(Head::Scaled, 3);
    let good_specs = specs(&paths, &good);
    let bad_specs = specs(&paths, &bad);
    let next_specs = specs(&paths, &next);
    let manifest = |shards| Manifest {
        role: Role::Target,
        shards,
    };
    let (old_id, old_bytes) = manifest(&good_specs).binding().unwrap();
    let (bad_id, bad_bytes) = manifest(&bad_specs).binding().unwrap();
    let (new_id, new_bytes) = manifest(&next_specs).binding().unwrap();
    assert_eq!(old_bytes, bad_bytes);
    assert_eq!(old_bytes, new_bytes);
    let mut generations = Generations::<ReducedTarget>::new(old_bytes + new_bytes);
    assert_eq!(
        generations.target(old_id, MODEL, None, None).err(),
        Some(Error::Unavailable)
    );

    write(&paths, &good);
    publish(&mut generations, &manifest(&good_specs), 4).unwrap();
    let old = generations.target(old_id, MODEL, None, None).unwrap();
    let old_serial = old.serial();
    let old_view = old.tensor(HEAD).unwrap();
    let old_head = old_view.bytes().to_vec();
    let old_probe = old.start(0, 1).unwrap().step(CANARY_ID).unwrap();
    let mut old_consumer = old.start(1, 1).unwrap();
    assert_eq!(old_consumer.step(CANARY_ID).unwrap(), old_probe);
    let mut control = old.start(1, 1).unwrap();
    control.step(CANARY_ID).unwrap();
    let old_next = control.step(1).unwrap();
    drop(control);
    let old_mapping = old.target.binding.weights.backing_liveness();
    drop(old);

    write(&paths, &bad);
    assert!(
        matches!(publish(&mut generations, &manifest(&bad_specs), 4),
        Err(Error::Canary(cause)) if cause.contains("output logits"))
    );
    assert_eq!(
        generations.target(bad_id, MODEL, None, None).err(),
        Some(Error::WrongRevision)
    );
    let still_old = generations.target(old_id, MODEL, None, None).unwrap();
    assert_eq!(still_old.serial(), old_serial);
    assert_eq!(
        still_old.start(0, 1).unwrap().step(CANARY_ID).unwrap(),
        old_probe
    );
    assert_eq!(used(&generations), old_bytes);
    drop(still_old);

    write(&paths, &next);
    publish(&mut generations, &manifest(&next_specs), 3).unwrap();
    let current = generations.target(new_id, MODEL, Some(1), None).unwrap();
    assert_eq!(current.serial(), old_serial + 1);
    assert_eq!(current.profile().context_limit(), 1);
    assert_eq!(current.profile().rope_scale(), RopeScale::X1);
    assert_ne!(current.tensor(HEAD).unwrap().bytes(), old_head);
    assert_eq!(
        generations.target(old_id, MODEL, None, None).err(),
        Some(Error::WrongRevision)
    );
    let mut new_consumer = current.start(0, 1).unwrap();
    assert!(matches!(new_consumer.step(3), Err(Error::Step(_))));
    assert_ne!(new_consumer.step(CANARY_ID).unwrap(), old_probe);
    assert_eq!(new_consumer.step(1), Err(Error::ContextFull { limit: 1 }));
    drop(current);
    drop(new_consumer);

    // Even if both source files are destroyed, the old graph and tensor keep
    // using the exact old mapping. The next replacement must cover overlap.
    fs::write(&paths[1], []).unwrap();
    assert!(old_mapping());
    assert_eq!(old_consumer.step(1).unwrap(), old_next);
    assert_eq!(used(&generations), old_bytes + new_bytes);
    assert_eq!(
        publish(&mut generations, &manifest(&next_specs), 3),
        Err(Error::WeightBudget {
            needed: new_bytes,
            available: 0,
        })
    );
    drop(old_consumer);
    assert!(old_mapping());
    assert_eq!(used(&generations), old_bytes + new_bytes);
    std::thread::spawn(move || assert_eq!(old_view.bytes(), old_head))
        .join()
        .unwrap();
    assert!(!old_mapping());
    assert_eq!(used(&generations), new_bytes);
    write(&paths, &next);
    publish(&mut generations, &manifest(&next_specs), 3).unwrap();
    assert_eq!(used(&generations), new_bytes);
    assert_eq!(
        generations
            .target(new_id, MODEL, None, None)
            .unwrap()
            .serial(),
        old_serial + 2
    );
}

#[test]
fn draft_and_target_keep_exact_identity_and_separate_profile_eligibility() {
    let scratch = Scratch::new();
    let paths = scratch.paths();
    let target = split(Head::Normal, 4);
    let draft = split(Head::Scaled, 4);
    let target_specs = specs(&paths, &target);
    let draft_specs = specs(&paths, &draft);
    let target_manifest = Manifest {
        role: Role::Target,
        shards: &target_specs,
    };
    let draft_manifest = Manifest {
        role: Role::Draft,
        shards: &draft_specs,
    };
    let (target_id, target_bytes) = target_manifest.binding().unwrap();
    let (draft_id, draft_bytes) = draft_manifest.binding().unwrap();
    let draft_as_target = Identity {
        role: Role::Target,
        ..draft_id
    };
    let mut generations = Generations::<ReducedTarget>::new(target_bytes + draft_bytes);
    assert_eq!(
        generations.replace_target(
            draft_as_target,
            &draft_manifest,
            MODEL,
            4,
            ReducedTarget::bind
        ),
        Err(Error::WrongRole {
            expected: Role::Target,
            supplied: Role::Draft
        })
    );
    assert_eq!(
        generations.replace_target(
            draft_as_target,
            &target_manifest,
            MODEL,
            4,
            ReducedTarget::bind
        ),
        Err(Error::WrongRevision)
    );
    assert_eq!(used(&generations), 0, "rejections precede I/O");

    write(&paths, &target);
    publish(&mut generations, &target_manifest, 4).unwrap();
    assert_eq!(generations.draft(draft_id).err(), Some(Error::Unavailable));
    let target_as_draft = Manifest {
        role: Role::Draft,
        shards: &target_specs,
    };
    assert_eq!(
        generations.replace_draft(target_as_draft.binding().unwrap().0, &target_as_draft),
        Err(Error::ConflictingRoles)
    );
    // A failing optional draft must not interfere with the ordinary target.
    assert!(
        matches!(generations.replace_draft(draft_id, &draft_manifest), Err(Error::Shard { index: 1, cause }) if cause.contains("SHA-256"))
    );
    let target_lease = generations
        .target(target_id, MODEL, None, Some("lossless"))
        .unwrap();
    assert!(target_lease.start(3, 1).unwrap().step(CANARY_ID).is_ok());
    assert_eq!(used(&generations), target_bytes);

    write(&paths, &draft);
    generations
        .replace_draft(draft_id, &draft_manifest)
        .unwrap();
    let draft_lease = generations.draft(draft_id).unwrap();
    assert_ne!(
        draft_lease.tensor(HEAD).unwrap().bytes(),
        target_lease.tensor(HEAD).unwrap().bytes()
    );
    assert_eq!(
        generations.draft(target_id).err(),
        Some(Error::WrongRole {
            expected: Role::Draft,
            supplied: Role::Target
        })
    );
    assert_eq!(
        generations.target(draft_id, MODEL, Some(1), None).err(),
        Some(Error::WrongRole {
            expected: Role::Target,
            supplied: Role::Draft
        })
    );
    assert_eq!(
        generations
            .target(draft_as_target, MODEL, Some(1), None)
            .err(),
        Some(Error::WrongRevision)
    );

    assert_eq!(
        generations
            .target(target_id, "fixture-target-256k", None, None)
            .err(),
        Some(Error::Profile(ProfileError::UnqualifiedAlias {
            alias: crate::profiles::ContextAlias::K256
        }))
    );
    assert_eq!(
        generations.target(target_id, MODEL, Some(5), None).err(),
        Some(Error::Profile(ProfileError::ContextLimitExceeded {
            requested: 5,
            limit: 4
        }))
    );
    assert_eq!(
        generations
            .target(target_id, MODEL, None, Some("quality"))
            .err(),
        Some(Error::Profile(ProfileError::UnsupportedQuality))
    );
    assert_eq!(target_lease.profile().check_budget(3, 1), Ok(()));
    assert_eq!(
        target_lease.start(4, 1).err(),
        Some(Error::Profile(ProfileError::TokenBudgetExceeded {
            required: 5,
            limit: 4
        }))
    );
}

#[test]
fn failed_split_then_bind_then_policy_leave_no_candidate_or_charge() {
    let scratch = Scratch::new();
    let paths = scratch.paths();
    let good = split(Head::Normal, 4);
    let missing = split(Head::Missing, 4);
    let mut swapped = good.clone();
    swapped.swap(0, 1);
    let swapped_specs = specs(&paths, &swapped);
    let missing_specs = specs(&paths, &missing);
    let good_specs = specs(&paths, &good);
    let manifest = |shards| Manifest {
        role: Role::Target,
        shards,
    };
    let (id, bytes) = manifest(&good_specs).binding().unwrap();
    let mut generations = Generations::<ReducedTarget>::new(bytes);

    write(&paths, &swapped);
    assert_ne!(manifest(&swapped_specs).binding().unwrap().0, id);
    assert!(
        matches!(publish(&mut generations, &manifest(&swapped_specs), 4), Err(Error::Splits(cause)) if cause.contains("split.no"))
    );
    assert_eq!(used(&generations), 0);
    write(&paths, &missing);
    assert!(
        matches!(publish(&mut generations, &manifest(&missing_specs), 4), Err(Error::Bind(cause)) if cause.contains(HEAD))
    );
    assert_eq!(used(&generations), 0);
    write(&paths, &good);
    assert_eq!(
        publish(&mut generations, &manifest(&good_specs), 5),
        Err(Error::NativeContext)
    );
    assert_eq!(
        publish(&mut generations, &manifest(&good_specs), 0),
        Err(Error::Policy(PolicyError::InvalidBaseContextLimit))
    );
    assert_eq!(
        generations.target(id, MODEL, None, None).err(),
        Some(Error::Unavailable)
    );
    assert_eq!(used(&generations), 0);
    publish(&mut generations, &manifest(&good_specs), 4).unwrap();
    assert_eq!(used(&generations), bytes);
    assert_eq!(
        generations.target(id, MODEL, None, None).unwrap().serial(),
        1
    );
}

#[test]
fn manifest_and_serial_bounds_precede_io() {
    let path = Path::new("not-a-source-file");
    let identity = Identity {
        role: Role::Draft,
        revision: [0; 32],
    };
    let mut generations = Generations::<ReducedTarget>::new(u64::MAX);
    let mut replace = |shards: &[ShardSpec<'_>]| {
        generations.replace_draft(
            identity,
            &Manifest {
                role: Role::Draft,
                shards,
            },
        )
    };
    let shard = |bytes| ShardSpec {
        path,
        bytes,
        digest: [1; 32],
    };
    assert_eq!(replace(&[]), Err(Error::ShardCount));
    assert_eq!(
        replace(&std::array::from_fn::<_, { MAX_SHARDS + 1 }, _>(|_| shard(
            24
        ))),
        Err(Error::ShardCount)
    );
    assert_eq!(replace(&[shard(23)]), Err(Error::ShardLength));
    assert_eq!(
        replace(&[
            shard(isize::MAX as u64),
            shard(isize::MAX as u64),
            shard(24)
        ]),
        Err(Error::WeightOverflow)
    );
    let shards = [shard(24)];
    let manifest = Manifest {
        role: Role::Draft,
        shards: &shards,
    };
    generations.serial = u64::MAX;
    assert_eq!(
        generations.replace_draft(manifest.binding().unwrap().0, &manifest),
        Err(Error::GenerationOverflow)
    );
    assert_eq!(used(&generations), 0);
}
