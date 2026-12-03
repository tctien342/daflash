//! A CUDA context and its driver library, shared within one mixer eval.
//! Tokenwise experts on the same card may take a lease. The leases are
//! thread-local (`Rc`), and calls restore a null current context on return.

use super::*;
use std::{cell::Cell, rc::Rc};

pub(crate) struct MixerContext {
    uuid: [u8; 16],
    driver: Driver,
    handles: ContextLifetime,
    poisoned: Cell<bool>,
}

// A context owns its modules and device allocations; graph/stream/pinned
// allocations that need explicit cleanup must retire before dropping a lease.
struct ContextLifetime {
    context: CUcontext,
    library: *mut c_void,
    destroy: unsafe extern "C" fn(CUcontext) -> c_int,
}

impl ContextLifetime {
    fn retire(&mut self) -> Result<(), String> {
        let context = mem::replace(&mut self.context, ptr::null_mut());
        let library = mem::replace(&mut self.library, ptr::null_mut());
        // SAFETY: the final context lease is gone; nothing can use these
        // handles again. An unconfirmed destroy deliberately retains libcuda.
        unsafe {
            if !context.is_null() {
                check((self.destroy)(context), "destroy mixer context")?;
            }
            if !library.is_null() {
                libc::dlclose(library);
            }
        }
        Ok(())
    }
}

impl Drop for ContextLifetime {
    fn drop(&mut self) {
        let _ = self.retire();
    }
}

impl MixerContext {
    pub(crate) fn open(uuid: [u8; 16]) -> Result<Rc<Self>, String> {
        let library = load()?;
        // SAFETY: the freshly loaded library is live and owns no context yet.
        let driver = match unsafe { Driver::resolve(library) } {
            Ok(driver) => driver,
            Err(error) => {
                // SAFETY: no context or resolved procedures escape this branch.
                unsafe { libc::dlclose(library) };
                return Err(error);
            }
        };
        let mut handles = ContextLifetime {
            context: ptr::null_mut(),
            library,
            destroy: driver.ctx_destroy,
        };
        no_foreign_context(&driver)?;
        // SAFETY: find verifies UUID and SM120, and create has one writable
        // slot owned by handles even on partial admission. No foreign context
        // was current. Creation leaves the new context current on this thread.
        unsafe {
            let card = super::qsa_device::find(&driver, uuid)?;
            check(
                (driver.ctx_create)(&mut handles.context, 0, card),
                "create mixer context",
            )?;
            if handles.context.is_null() {
                return Err("mixer context create returned null".into());
            }
            check(
                (driver.ctx_set_current)(ptr::null_mut()),
                "leave new mixer context",
            )?;
        }
        Ok(Rc::new(Self {
            uuid,
            driver,
            handles,
            poisoned: Cell::new(false),
        }))
    }

    pub(super) fn attach(uuid: [u8; 16], shared: Option<&Rc<Self>>) -> Result<Rc<Self>, String> {
        match shared {
            Some(owner) if owner.uuid != uuid => {
                Err("mixer context belongs to a different card".into())
            }
            Some(owner) if !owner.is_live() => Err("mixer context is poisoned".into()),
            Some(owner) => Ok(Rc::clone(owner)),
            None => Self::open(uuid),
        }
    }

    pub(super) fn driver(&self) -> Driver {
        self.driver
    }
    pub(super) fn library(&self) -> *mut c_void {
        self.handles.library
    }
    pub(super) fn raw(&self) -> CUcontext {
        self.handles.context
    }
    pub(super) fn is_live(&self) -> bool {
        !self.poisoned.get()
    }
    pub(super) fn poison(&self) {
        self.poisoned.set(true);
    }

    // Report retirement errors from the last consuming close. A normal Drop
    // takes the same once-only retirement path through ContextLifetime.
    pub(super) fn release(owner: Rc<Self>) -> Result<(), String> {
        if let Some(mut owner) = Rc::into_inner(owner) {
            owner.handles.retire()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DESTROYS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn fail_destroy(_: CUcontext) -> c_int {
        DESTROYS.fetch_add(1, Ordering::Relaxed);
        719
    }

    #[test]
    fn mixer_context_failed_destroy_is_not_retried() {
        let mut handles = ContextLifetime {
            context: ptr::dangling_mut(),
            library: ptr::null_mut(),
            destroy: fail_destroy,
        };
        assert!(handles.retire().unwrap_err().contains("719"));
        drop(handles);
        assert_eq!(DESTROYS.load(Ordering::Relaxed), 1);
    }
}
