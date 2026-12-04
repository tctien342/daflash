//! LOD-02: the two direct lanes for one batch of staged pages.
//!
//! `read_ring` is the primary lane: one submission per bounded wave, then a full terminal
//! drain of that wave's completions. `read_pread` is the fallback and QA arm: a small fixed
//! set of positional `O_DIRECT` reads on scoped threads, so spawn and join cost is inside
//! the batch's own timing. Both take pages that already passed the same-inode statx
//! alignment contract, and both require every requested byte: a short result is an error,
//! never an implied EOF. Both report a data or short failure ahead of a capability one, so
//! an automatic downgrade can never hide a read that returned the wrong bytes.
use std::io;

use io_uring::{opcode, types};

use super::{
    linux::DirectFile,
    reader::{Attempt, Error, Page, MAX_INTERRUPTS},
};

/// Threads in the positional pool, and the largest wave this lane publishes at once.
pub(super) const POOL: usize = 4;

/// Read `pages` into their staging regions over the ring, and return the bytes the kernel
/// returned.
///
/// Buffer and descriptor lifetime: the kernel holds the address and descriptor of every
/// submitted request until it posts that request's completion. This function owns the only
/// `&mut staging` for the call, takes one base address from it and derives the read
/// addresses from that base, submits at most one queue capacity of requests at a time, and
/// drains every one of them before returning — on a completion error as well as on success.
/// The next wave is only pushed after the previous one is empty. A panic between the first
/// publication and the last completion aborts rather than unwind past that point. The one
/// state userspace cannot resolve is a failed `io_uring_enter` after requests were queued:
/// the kernel's accounting is then unknown, so that is a fail-stop too.
pub(super) fn read_ring(
    ring: &mut io_uring::IoUring,
    direct: &DirectFile,
    pages: &[Page],
    staging: &mut [u8],
) -> Attempt {
    let fd = direct.fd();
    for page in pages {
        let Some(dst) = staging
            .get(page.staged..)
            .and_then(|rest| rest.get(..page.len))
        else {
            return Attempt::failed(Error::Limit);
        };
        if !direct.alignment.accepts(page.offset, dst) {
            return Attempt::failed(Error::DirectUnavailable);
        }
    }
    let capacity = ring.submission().capacity().min(u64::BITS as usize - 1);
    let base = staging.as_mut_ptr();
    let mut issued = 0u64;
    let mut returned = 0u64;
    let mut fence = Fence::new();
    for (wave_start, wave) in pages.chunks(capacity).enumerate() {
        let wave_start = wave_start * capacity;
        fence.arm();
        {
            let mut queue = ring.submission();
            for (index, page) in wave.iter().enumerate() {
                // SAFETY: the address is derived from the base of the caller's staging
                // slice, and validation above proved this page's range inside it.
                let address = unsafe { base.add(page.staged) };
                let entry = opcode::Read::new(types::Fd(fd), address, page.len as u32)
                    .offset(page.offset)
                    .build()
                    .user_data((wave_start + index) as u64);
                // SAFETY: the entry names a live descriptor and a buffer that stays borrowed
                // until this wave is drained; the queue cannot overflow because `wave` was
                // cut to the queue's own capacity.
                if unsafe { queue.push(&entry) }.is_err() {
                    fenced_fail_stop("submission queue full below its capacity", None);
                }
            }
        }
        issued += wave.iter().map(|page| page.len as u64).sum::<u64>();
        // Phase one: submit until the kernel has accepted this whole wave. `submit` asks
        // for no completion, so nothing here can wait for more than was accepted. A short
        // positive return is normal and just means "call again"; a zero return with entries
        // still queued is no progress at all, which cannot be retried into success.
        let mut accepted = 0;
        while accepted < wave.len() {
            match ring.submitter().submit() {
                Ok(0) => fenced_fail_stop("submit accepted no queued entry", None),
                Ok(count) if count <= wave.len() - accepted => accepted += count,
                Ok(_) => fenced_fail_stop("submit accepted more entries than were queued", None),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                // The queue may or may not have reached the kernel: the buffers cannot be
                // released safely, so stop the process instead of guessing.
                Err(error) => fenced_fail_stop("io_uring enter submit", Some(error)),
            }
        }
        // Phase two: every entry of this wave is accepted, so asking for `outstanding`
        // completions never exceeds what the kernel holds. `submit_and_wait` finds an empty
        // submission queue here and only waits; a signal may wake it early, and the loop
        // re-enters with the completions still outstanding.
        let mut outstanding = wave.len();
        let mut seen = 0u64;
        let mut failure = None;
        let mut capability = None;
        while outstanding > 0 {
            match ring.submitter().submit_and_wait(outstanding) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => fenced_fail_stop("io_uring enter wait", Some(error)),
            }
            // Consume and classify every posted completion, including failed reads, so the
            // queued requests are terminal before the return path can free anything.
            while let Some(completion) = ring.completion().next() {
                let Ok(index) = usize::try_from(completion.user_data()) else {
                    fenced_fail_stop("completion outside the submitted wave", None);
                };
                let local = match index.checked_sub(wave_start) {
                    Some(local) if local < wave.len() && seen & (1 << local) == 0 => local,
                    _ => fenced_fail_stop("completion outside the submitted wave", None),
                };
                seen |= 1 << local;
                let Some(left) = outstanding.checked_sub(1) else {
                    fenced_fail_stop("more completions than submitted requests", None);
                };
                outstanding = left;
                let page = &wave[local];
                let result = completion.result();
                match usize::try_from(result) {
                    Ok(count) if count == page.len => returned += count as u64,
                    Ok(count) => {
                        failure.get_or_insert(Error::Short {
                            offset: page.offset,
                            want: page.len,
                            got: count,
                        });
                    }
                    Err(_) => {
                        let error = io::Error::from_raw_os_error(-result);
                        if unavailable(&error) {
                            capability.get_or_insert(Error::DirectUnavailable);
                        } else {
                            failure.get_or_insert(Error::Io(error));
                        }
                    }
                }
            }
        }
        fence.disarm();
        if let Some(error) = failure.or(capability) {
            return Attempt {
                issued,
                returned,
                error: Some(error),
            };
        }
    }
    Attempt {
        issued,
        returned,
        error: None,
    }
}

/// Read `pages` with positional `O_DIRECT` reads. A one-page batch reads on the calling
/// thread; a larger one uses scoped workers, whose spawn and join cost is part of this
/// batch's elapsed time.
pub(super) fn read_pread(
    direct: &DirectFile,
    pages: &[Page],
    staging: &mut [u8],
) -> Attempt {
    if pages.len() <= 1 {
        return read_group(direct, pages, staging);
    }
    let threads = POOL.min(pages.len());
    let per_thread = pages.len().div_ceil(threads);
    let mut groups = Vec::with_capacity(threads);
    let mut rest = staging;
    let mut first = 0;
    while first < pages.len() {
        let last = (first + per_thread).min(pages.len());
        let bytes: usize = pages[first..last].iter().map(|page| page.len).sum();
        let (head, tail) = rest.split_at_mut(bytes);
        groups.push((&pages[first..last], head));
        rest = tail;
        first = last;
    }
    let totals = std::thread::scope(|scope| {
        let workers: Vec<_> = groups
            .into_iter()
            .map(|(group, dst)| scope.spawn(move || read_group(direct, group, dst)))
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("pread worker panicked"))
            .collect::<Vec<_>>()
    });
    let mut attempt = Attempt::failed(Error::DirectUnavailable);
    let mut failure = None;
    let mut capability = false;
    for group in totals {
        attempt.issued += group.issued;
        attempt.returned += group.returned;
        match group.error {
            None => {}
            // A direct-unavailable group must not hide a data or short failure elsewhere.
            Some(Error::DirectUnavailable) => capability = true,
            Some(error) => {
                failure.get_or_insert(error);
            }
        }
    }
    attempt.error = failure.or(capability.then_some(Error::DirectUnavailable));
    attempt
}

fn read_group(direct: &DirectFile, pages: &[Page], staging: &mut [u8]) -> Attempt {
    let mut issued = 0;
    let mut returned = 0;
    let mut at = 0;
    for page in pages {
        issued += page.len as u64;
        if let Err(error) = read_exact_at(direct, page, &mut staging[at..at + page.len]) {
            return Attempt {
                issued,
                returned,
                error: Some(error),
            };
        }
        at += page.len;
        returned += page.len as u64;
    }
    Attempt {
        issued,
        returned,
        error: None,
    }
}

fn read_exact_at(direct: &DirectFile, page: &Page, dst: &mut [u8]) -> Result<(), Error> {
    let mut attempts = 0;
    loop {
        match direct.read_at(page.offset, dst) {
            Ok(count) if count == dst.len() => return Ok(()),
            Ok(count) => {
                return Err(Error::Short {
                    offset: page.offset,
                    want: dst.len(),
                    got: count,
                });
            }
            Err(error)
                if error.kind() == io::ErrorKind::Interrupted && attempts < MAX_INTERRUPTS =>
            {
                attempts += 1;
            }
            Err(error) if unavailable(&error) => return Err(Error::DirectUnavailable),
            Err(error) => return Err(Error::Io(error)),
        }
    }
}

/// The error classes that mean "this descriptor or filesystem cannot do direct I/O", as
/// opposed to "this read failed". Only these may downgrade an automatic reader.
fn unavailable(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::Unsupported
        || matches!(
            error.raw_os_error(),
            Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS)
        )
}

/// Armed for the span between the first published request and the last completion of a
/// wave. Unwinding through that span would free buffers the kernel may still write, so it
/// aborts instead. No fixed buffers are registered, so a terminal abort is the cleanup.
impl Attempt {
    fn failed(error: Error) -> Self {
        Self {
            issued: 0,
            returned: 0,
            error: Some(error),
        }
    }
}

struct Fence {
    armed: bool,
}

impl Fence {
    fn new() -> Self {
        Self { armed: false }
    }

    fn arm(&mut self) {
        self.armed = true;
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        if self.armed {
            fenced_fail_stop("unwound with submitted requests outstanding", None);
        }
    }
}

/// No fixed buffers are in use, so a terminal abort is the cleanup: the kernel's view of a
/// queued-but-unknown request cannot be fenced from userspace, and returning would let the
/// staging allocation go while a request may still write into it.
fn fenced_fail_stop(what: &str, error: Option<io::Error>) -> ! {
    match error {
        Some(error) => eprintln!("daflash: ple_io fail-stop: {what}: {error}"),
        None => eprintln!("daflash: ple_io fail-stop: {what}"),
    }
    std::process::abort()
}
