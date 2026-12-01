use super::*;
use crate::kernels;
use std::cell::Cell;

const ONE_ROW: Matvec = Matvec {
    dtype: DType::Q8_0,
    width: 32,
    rows: 1,
    contract: 1,
};

fn raw(uuid: u8, pci: Option<[u32; 4]>, generation: u64) -> Observation<'static> {
    Observation {
        uuid: Some([uuid; 16]),
        pci,
        generation: NonZeroU64::new(generation).unwrap(),
        memory: MemoryDomain::Dedicated,
        matvecs: &[ONE_ROW],
    }
}

struct Fixture<'a> {
    count: Result<usize, DriverError>,
    rows: Vec<Result<Observation<'a>, DriverError>>,
    reads: Cell<usize>,
}

impl<'a> Fixture<'a> {
    fn new<const N: usize>(rows: [Result<Observation<'a>, DriverError>; N]) -> Self {
        Self {
            count: Ok(N),
            rows: Vec::from(rows),
            reads: Cell::new(0),
        }
    }
}

impl InventorySource for Fixture<'_> {
    fn count(&self) -> Result<usize, DriverError> {
        self.count
    }

    fn describe(&self, ordinal: usize) -> Result<Observation<'_>, DriverError> {
        self.reads.set(self.reads.get() + 1);
        self.rows[ordinal]
    }
}

fn reports(inventory: &Inventory, backend: Backend, ordinal: Option<usize>, reason: IssueKind) {
    assert!(inventory.issues().contains(&Issue {
        backend,
        ordinal,
        reason
    }));
}

#[test]
fn distinct_uuids_stay_separate_and_same_uuid_uses_one_route() {
    let mut integrated = raw(4, Some([0, 9, 0, 0]), 1);
    integrated.memory = MemoryDomain::SharedHost;
    let cuda = Fixture::new([Ok(raw(1, Some([0, 2, 0, 0]), 1)), Ok(raw(2, None, 1))]);
    let vulkan = Fixture::new([Ok(raw(1, None, 1)), Ok(integrated)]);
    let inventory = Inventory::scan(Some(&cuda), Some(&vulkan));

    let routes = inventory.routes();
    assert_eq!(routes.len(), 3);
    assert_eq!(routes[0].handle.backend, Backend::Cuda);
    assert_eq!(routes[1].handle.backend, Backend::Cuda);
    assert_eq!(routes[2].handle.backend, Backend::Vulkan);
    assert_eq!(routes[2].memory, MemoryDomain::SharedHost);
    for route in routes {
        assert_eq!(route.matvecs(), &[ONE_ROW]);
        assert_eq!(inventory.check(route.handle, ONE_ROW), Ok(()));
    }
    reports(
        &inventory,
        Backend::Vulkan,
        Some(0),
        IssueKind::DuplicateIdentity,
    );
}

#[test]
fn incomplete_pci_and_nil_uuid_do_not_establish_separation() {
    let unknown = [Ok(raw(0, Some([0, 1, 32, 0]), 1)), Ok(raw(0, None, 1))];
    let cuda = Fixture::new(unknown);
    let inventory = Inventory::scan(Some(&cuda), None);
    assert_eq!(inventory.routes().len(), 1);
    reports(
        &inventory,
        Backend::Cuda,
        Some(1),
        IssueKind::UnprovenSeparation,
    );

    let mut known = raw(0, Some([0, 1, 0, 0]), 1);
    known.uuid = None;
    let vulkan_rows = [Ok(known), Ok(raw(0, Some([0, 1, 0, 1]), 1))];
    let vulkan = Fixture::new(vulkan_rows);
    let inventory = Inventory::scan(Some(&cuda), Some(&vulkan));
    assert_eq!(inventory.routes().len(), 2);
    assert!(
        inventory
            .routes()
            .iter()
            .all(|route| route.handle.backend == Backend::Vulkan)
    );
    for ordinal in 0..2 {
        reports(
            &inventory,
            Backend::Cuda,
            Some(ordinal),
            IssueKind::UnprovenSeparation,
        );
    }
}

#[test]
fn transitive_uuid_pci_conflict_never_merges_capabilities_or_duplicates_routes() {
    let cuda = Fixture::new([Ok(raw(1, None, 1))]);
    let different_matvec = Matvec {
        width: 64,
        ..ONE_ROW
    };
    let capabilities = [different_matvec];
    let mut bridge = raw(1, Some([0, 2, 0, 0]), 1);
    bridge.matvecs = &capabilities;
    let conflicting = raw(2, Some([0, 2, 0, 0]), 1);
    for observations in [[Ok(bridge), Ok(conflicting)], [Ok(conflicting), Ok(bridge)]] {
        let vulkan = Fixture::new(observations);
        let inventory = Inventory::scan(Some(&cuda), Some(&vulkan));
        assert_eq!(inventory.routes().len(), 1);
        let handle = inventory.routes()[0].handle;
        assert_eq!(handle.backend, Backend::Cuda);
        assert_eq!(inventory.check(handle, ONE_ROW), Ok(()));
        assert_eq!(
            inventory.check(handle, different_matvec),
            Err(EligibilityError::Unsupported)
        );
        reports(
            &inventory,
            Backend::Vulkan,
            Some(0),
            IssueKind::ConflictingIdentity,
        );
        reports(
            &inventory,
            Backend::Vulkan,
            Some(1),
            IssueKind::ConflictingIdentity,
        );
    }
}

#[test]
fn eligibility_matches_dtype_shape_and_numerical_contract_exactly() {
    let cuda = Fixture::new([Ok(raw(1, None, 1))]);
    let inventory = Inventory::scan(Some(&cuda), None);
    let handle = inventory.routes()[0].handle;
    assert_eq!(inventory.check(handle, ONE_ROW), Ok(()));
    for request in [
        Matvec {
            dtype: DType::Q6K,
            ..ONE_ROW
        },
        Matvec { rows: 2, ..ONE_ROW },
        Matvec {
            width: 64,
            ..ONE_ROW
        },
        Matvec {
            contract: 2,
            ..ONE_ROW
        },
        Matvec {
            width: 33,
            ..ONE_ROW
        },
    ] {
        assert_eq!(
            inventory.check(handle, request),
            Err(EligibilityError::Unsupported)
        );
    }
}

#[test]
fn oversized_inventory_stops_before_reading_and_errors_stay_local() {
    let broken = Fixture {
        count: Ok(usize::MAX),
        ..Fixture::new([])
    };
    let vulkan = Fixture::new([Err(DriverError::OutOfMemory), Ok(raw(2, None, 1))]);
    let inventory = Inventory::scan(Some(&broken), Some(&vulkan));
    assert_eq!(broken.reads.get(), 0);
    assert_eq!(vulkan.reads.get(), 2);
    assert_eq!(inventory.routes().len(), 1);
    let handle = inventory.routes()[0].handle;
    assert_eq!(handle.ordinal, 1);
    assert_eq!(inventory.check(handle, ONE_ROW), Ok(()));
    reports(&inventory, Backend::Cuda, None, IssueKind::TooManyDevices);
    reports(
        &inventory,
        Backend::Vulkan,
        Some(0),
        IssueKind::Driver(DriverError::OutOfMemory),
    );
}

#[test]
fn exact_device_limit_and_capability_limit_are_accepted() {
    let variants: [Matvec; MAX_MATVECS] = std::array::from_fn(|i| Matvec {
        width: 32 * (i as u64 + 1),
        ..ONE_ROW
    });
    let rows: [_; MAX_DEVICES] = std::array::from_fn(|i| {
        let mut device = raw((i + 1) as u8, None, 1);
        device.matvecs = &variants;
        Ok(device)
    });
    let cuda = Fixture::new(rows);
    let inventory = Inventory::scan(Some(&cuda), None);
    assert_eq!(cuda.reads.get(), MAX_DEVICES);
    assert_eq!(inventory.routes().len(), MAX_DEVICES);
    for route in inventory.routes() {
        assert_eq!(route.matvecs(), &variants);
        assert_eq!(
            inventory.check(route.handle, variants[MAX_MATVECS - 1]),
            Ok(())
        );
    }
}

#[test]
fn invalid_or_empty_capabilities_cannot_hide_a_usable_alias() {
    let oversized = [ONE_ROW; MAX_MATVECS + 1];
    let mut bad = raw(1, None, 1);
    bad.matvecs = &oversized;
    let mut empty = raw(2, None, 1);
    empty.matvecs = &[];
    let mut bad_shape = raw(3, None, 1);
    bad_shape.matvecs = &[Matvec {
        width: 31,
        ..ONE_ROW
    }];
    let cuda_rows = [Ok(bad), Ok(empty), Ok(bad_shape)];
    let cuda = Fixture::new(cuda_rows);
    let vulkan = Fixture::new([
        Ok(raw(1, None, 1)),
        Ok(raw(2, None, 1)),
        Ok(raw(3, None, 1)),
    ]);
    let inventory = Inventory::scan(Some(&cuda), Some(&vulkan));
    assert_eq!(inventory.routes().len(), 3);
    assert!(
        inventory
            .routes()
            .iter()
            .all(|route| route.handle.backend == Backend::Vulkan)
    );
    for ordinal in 0..3 {
        reports(
            &inventory,
            Backend::Cuda,
            Some(ordinal),
            IssueKind::InvalidCapabilities,
        );
    }
}

#[test]
fn missing_or_incompatible_backends_leave_the_cpu_fallback_usable() {
    let incompatible = Fixture {
        count: Err(DriverError::Incompatible),
        ..Fixture::new([])
    };
    let inventory = Inventory::scan(None, Some(&incompatible));
    assert!(inventory.routes().is_empty());
    assert_eq!(incompatible.reads.get(), 0);
    reports(
        &inventory,
        Backend::Cuda,
        None,
        IssueKind::Driver(DriverError::Unavailable),
    );
    reports(
        &inventory,
        Backend::Vulkan,
        None,
        IssueKind::Driver(DriverError::Incompatible),
    );

    // A CPU caller may decline the GPU path without consulting a runtime selector.
    // GGUF scale = 0.5; first signed quant = -2; last = 3.
    let mut packed = [0_u8; 34];
    packed[1] = 0x38;
    packed[2] = 254;
    packed[33] = 3;
    let mut input = [0.0; 32];
    input[0] = 2.0;
    input[31] = 4.0;
    assert_eq!(
        kernels::dot_row(ONE_ROW.dtype, &packed, &input).unwrap(),
        4.0
    );
}

#[test]
fn lost_and_replaced_route_rejects_old_handle_without_affecting_other_gpu() {
    let cuda = Fixture::new([Ok(raw(1, None, 1))]);
    let vulkan = Fixture::new([Ok(raw(2, None, 9))]);
    let first = Inventory::scan(Some(&cuda), Some(&vulkan));
    let old = first.routes()[0].handle;
    let other = first.routes()[1].handle;
    assert_eq!(first.check(old, ONE_ROW), Ok(()));

    let lost = Fixture::new([Err(DriverError::DeviceLost)]);
    let middle = Inventory::scan(Some(&lost), Some(&vulkan));
    assert_eq!(
        middle.check(old, ONE_ROW),
        Err(EligibilityError::Unavailable)
    );
    assert_eq!(middle.check(other, ONE_ROW), Ok(()));
    reports(
        &middle,
        Backend::Cuda,
        Some(0),
        IssueKind::Driver(DriverError::DeviceLost),
    );

    let replacement = Fixture::new([Ok(raw(1, None, 2))]);
    let current = Inventory::scan(Some(&replacement), Some(&vulkan));
    let new = current.routes()[0].handle;
    assert_eq!(
        old.coordinates(),
        (Backend::Cuda, 0, NonZeroU64::new(1).unwrap())
    );
    assert_eq!(
        new.coordinates(),
        (Backend::Cuda, 0, NonZeroU64::new(2).unwrap())
    );
    assert_eq!(current.check(old, ONE_ROW), Err(EligibilityError::Stale));
    assert_eq!(current.check(new, ONE_ROW), Ok(()));
    assert_eq!(current.check(other, ONE_ROW), Ok(()));
}
