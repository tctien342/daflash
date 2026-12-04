//! Host fault injection at the real `LongWindows` ownership boundary.
//! All Driver calls resolve directly to fixture functions; no CUDA is loaded.
use super::super::CUfunction;
use super::super::prefill_admission::{AdmissionFault, admit_pair};
use super::{CUdeviceptr, Driver, LongWindows, in_context};
use std::{
    cell::RefCell,
    ffi::{c_char, c_int, c_uint, c_void},
    ptr,
};

#[derive(Default)]
struct DriverLog {
    alloc: usize,
    fail_alloc: usize,
    current: *mut c_void,
    nulls: usize,
    fail_leave: usize,
    fail_verify: usize,
    free: usize,
    fail_free: usize,
    order: Vec<&'static str>,
    live_host: Vec<*mut c_void>,
}

thread_local! {
    static LOG: RefCell<DriverLog> = RefCell::new(DriverLog::default());
}

unsafe extern "C" fn current(out: *mut *mut c_void) -> c_int {
    LOG.with_borrow(|log| {
        if log.nulls != 0 && log.nulls == log.fail_verify {
            return 701;
        }
        // SAFETY: the caller supplies a writable context out-parameter.
        unsafe { out.write(log.current) };
        0
    })
}

unsafe extern "C" fn set_current(context: *mut c_void) -> c_int {
    LOG.with_borrow_mut(|log| {
        if context.is_null() {
            log.nulls += 1;
            if log.nulls == log.fail_leave {
                return 701;
            }
        }
        log.current = context;
        0
    })
}

unsafe extern "C" fn lookup(out: *mut CUfunction, _: *mut c_void, _: *const c_char) -> c_int {
    // SAFETY: `entry` supplies its writable local. No mock call dereferences the handle.
    unsafe { out.write(ptr::dangling_mut()) };
    0
}

unsafe extern "C" fn object(out: *mut *mut c_void, _: c_uint) -> c_int {
    // SAFETY: the caller supplies a writable local. The handle is opaque.
    unsafe { out.write(ptr::dangling_mut()) };
    0
}

unsafe extern "C" fn device_alloc(out: *mut CUdeviceptr, _: usize) -> c_int {
    // SAFETY: the caller supplies a writable local. The address is never dereferenced.
    unsafe { out.write(256) };
    0
}

unsafe extern "C" fn host_alloc(out: *mut *mut c_void, len: usize, _: c_uint) -> c_int {
    LOG.with_borrow_mut(|log| {
        log.alloc += 1;
        if log.alloc == log.fail_alloc {
            return 2;
        }
        // SAFETY: `malloc` returns a writable allocation or null. The real window
        // constructor may touch every byte; release passes it back to `host_free`.
        let base = unsafe { libc::malloc(len) };
        if base.is_null() {
            return 2;
        }
        log.live_host.push(base);
        // SAFETY: Batch::sized passes a writable local as the output argument.
        unsafe { out.write(base) };
        0
    })
}

unsafe extern "C" fn host_free(base: *mut c_void) -> c_int {
    LOG.with_borrow_mut(|log| {
        log.free += 1;
        if log.fail_free == log.free {
            return 701;
        }
        let Some(index) = log.live_host.iter().position(|&p| p == base) else {
            return 1;
        };
        log.live_host.swap_remove(index);
        // SAFETY: the removed pointer was allocated by `host_alloc`, exactly once.
        unsafe { libc::free(base) };
        log.order.push("pin");
        0
    })
}

macro_rules! stub {
    ($status:expr; $($arg:ty),* $(,)?) => {{
        unsafe extern "C" fn call($(_: $arg),*) -> c_int { $status }
        call
    }};
}

fn driver() -> Driver {
    type Opaque = *mut c_void;
    Driver {
        init: stub!(999; c_uint),
        device_get_count: stub!(999; *mut c_int),
        device_get: stub!(999; *mut c_int, c_int),
        device_get_uuid: stub!(999; *mut [u8; 16], c_int),
        device_get_attribute: stub!(999; *mut c_int, c_int, c_int),
        ctx_get_current: current,
        ctx_set_current: set_current,
        ctx_create: stub!(999; *mut Opaque, c_uint, c_int),
        ctx_synchronize: stub!(999; ),
        ctx_destroy: stub!(999; Opaque),
        module_load: stub!(999; *mut Opaque, *const c_char),
        module_get_function: lookup,
        mem_alloc: device_alloc,
        mem_get_info: stub!(999; *mut usize, *mut usize),
        mem_free: stub!(999; CUdeviceptr),
        mem_set_d32: stub!(999; CUdeviceptr, c_uint, usize),
        memcpy_h_to_d: stub!(999; CUdeviceptr, *const c_void, usize),
        memcpy_d_to_h: stub!(999; Opaque, CUdeviceptr, usize),
        stream_create: object,
        stream_sync: stub!(999; Opaque),
        stream_query: stub!(999; Opaque),
        stream_destroy: stub!(999; Opaque),
        event_create: object,
        event_record: stub!(0; Opaque, Opaque),
        event_destroy: stub!(999; Opaque),
        stream_wait_event: stub!(0; Opaque, Opaque, c_uint),
        mem_host_alloc: host_alloc,
        mem_free_host: host_free,
        memcpy_h_to_d_async: stub!(999; CUdeviceptr, *const c_void, usize, Opaque),
        memcpy_d_to_h_async: stub!(999; Opaque, CUdeviceptr, usize, Opaque),
        launch_kernel: stub!(999; CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Opaque, *mut Opaque, *mut Opaque),
    }
}

// Real LongWindows/Batch allocation and rollback, with the backend's final
// context destruction represented by a drop receipt. A driver fault cannot
// skip the actual pin-owning layer and still satisfy this fixture.
struct Card {
    owner: LongWindows,
    retirement: ContextRetirement,
}

struct ContextRetirement;

impl Drop for ContextRetirement {
    fn drop(&mut self) {
        LOG.with_borrow_mut(|log| log.order.push("context"));
    }
}

fn attempt() -> Result<[Card; 2], AdmissionFault> {
    let cards = std::array::from_fn(|i| Card {
        owner: LongWindows::empty(driver(), (i + 1) as *mut c_void),
        retirement: ContextRetirement,
    });
    admit_pair(
        cards,
        |_, card| {
            let _held = &card.retirement;
            let (driver, context) = (card.owner.driver, card.owner.context);
            // SAFETY: the stub handles are accepted by this fixture, and each
            // card owns the real allocations through the admission decision.
            unsafe {
                in_context(&driver, context, || {
                    card.owner
                        .allocate_eval(ptr::dangling_mut(), 704, 256, false)
                })
            }
        },
        |card| {
            let (driver, context) = (card.owner.driver, card.owner.context);
            // SAFETY: no wave was submitted on the private mock contexts.
            unsafe { in_context(&driver, context, || card.owner.rollback_eval()) }
        },
    )
}

#[test]
fn eval_admission_second_card_partial_oom_unpins_both_cards_before_retire() {
    LOG.with_borrow_mut(|log| {
        *log = DriverLog {
            fail_alloc: 6,
            ..DriverLog::default()
        }
    });
    assert!(matches!(attempt(), Err(AdmissionFault::Clean(error)) if error.contains("CUresult 2")));
    LOG.with_borrow(|log| {
        assert_eq!(log.alloc, 6);
        assert!(log.live_host.is_empty());
        assert_eq!(
            log.order,
            ["pin", "pin", "pin", "pin", "pin", "context", "context"]
        );
        assert!(log.current.is_null());
    });
}

fn check_unknown(fault: DriverLog) {
    LOG.with_borrow_mut(|log| *log = fault);
    assert!(
        matches!(attempt(), Err(AdmissionFault::Unknown(error)) if error.contains("CUresult 701"))
    );
    LOG.with_borrow_mut(|log| {
        assert_eq!(log.alloc, 8);
        assert_eq!(log.nulls, 2);
        assert_eq!(log.live_host.len(), 8);
        assert!(log.order.is_empty());
        // The mock fixture can release malloc storage independently of Driver
        // custody. The actual owners must not have run any destructor.
        for pin in log.live_host.drain(..) {
            // SAFETY: each distinct mock malloc is still live by the above checks.
            unsafe { libc::free(pin) };
        }
    });
}

#[test]
fn eval_admission_leave_failure_quarantines_the_whole_pair() {
    check_unknown(DriverLog {
        fail_leave: 2,
        ..DriverLog::default()
    });
}

#[test]
fn eval_admission_current_context_failure_quarantines_the_whole_pair() {
    check_unknown(DriverLog {
        fail_verify: 2,
        ..DriverLog::default()
    });
}

#[test]
fn eval_admission_unconfirmed_rollback_does_not_retire_or_repeat_free() {
    LOG.with_borrow_mut(|log| {
        *log = DriverLog {
            fail_alloc: 6,
            fail_free: 2,
            ..DriverLog::default()
        }
    });
    assert!(
        matches!(attempt(), Err(AdmissionFault::Unknown(error)) if error.contains("CUresult 701"))
    );
    LOG.with_borrow_mut(|log| {
        assert_eq!(log.free, 4);
        assert_eq!(log.order, ["pin", "pin", "pin"]);
        assert_eq!(log.live_host.len(), 2);
        for pin in log.live_host.drain(..) {
            // SAFETY: only the mock is authorized to reclaim its remaining mallocs.
            unsafe { libc::free(pin) };
        }
    });
}
