//! Discrete event fixtures for slot reuse, single-flight transfers and placement.
use std::collections::{BTreeMap, BTreeSet};
use std::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Ticket {
    slot: usize,
    epoch: u64,
}

#[derive(Default)]
struct Slot {
    epoch: u64,
    active: bool,
    committed: u32,
}

#[derive(Default)]
struct Pool {
    slots: [Slot; 4],
}

impl Pool {
    fn admit(&mut self) -> Option<Ticket> {
        let (slot, row) = self.slots.iter_mut().enumerate().find(|(_, s)| !s.active)?;
        row.epoch += 1;
        row.active = true;
        row.committed = 0;
        Some(Ticket {
            slot,
            epoch: row.epoch,
        })
    }
    fn close(&mut self, id: Ticket) {
        let row = &mut self.slots[id.slot];
        if row.epoch == id.epoch {
            row.active = false;
        }
    }
    fn commit(&mut self, id: Ticket) -> bool {
        let row = &mut self.slots[id.slot];
        if !row.active || row.epoch != id.epoch {
            return false;
        }
        row.committed += 1;
        true
    }
}

// A single immutable model/layout is used by this fixture. Production keys also carry their identity.
#[derive(Default)]
struct Transfers {
    pending: BTreeMap<(usize, u32), BTreeSet<Ticket>>,
    resident: BTreeSet<(usize, u32)>,
    bytes_scheduled: u64,
}
impl Transfers {
    fn need(&mut self, device: usize, expert: u32, id: Ticket, bytes: u64) {
        let key = (device, expert);
        if self.resident.contains(&key) {
            return;
        }
        let waiters = self.pending.entry(key).or_default();
        if waiters.is_empty() {
            self.bytes_scheduled += bytes;
        }
        waiters.insert(id);
    }
    fn land(&mut self, device: usize, expert: u32) -> BTreeSet<Ticket> {
        let key = (device, expert);
        let Some(waiters) = self.pending.remove(&key) else {
            return BTreeSet::new();
        };
        self.resident.insert(key);
        waiters
    }
}
struct Device {
    name: &'static str,
    ready: u64,
    compute: u64,
    copy: u64,
}

// Units are logical ticks. Transfers share one host path and can overlap queued compute.
fn place(devices: &[Device], link_ready: u64) -> (usize, u64) {
    devices
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let data_ready = if d.copy == 0 { 0 } else { link_ready + d.copy };
            (i, d.ready.max(data_ready) + d.compute)
        })
        .min_by_key(|&(i, finish)| (finish, i))
        .expect("fixture contains at least the CPU")
}

fn device(name: &'static str, compute: u64, copy: u64) -> Device {
    Device {
        name,
        ready: 0,
        compute,
        copy,
    }
}

fn run(mode: &str) -> Result<(), &'static str> {
    let mut devices = vec![device("CPU", 11, 0)];
    match mode {
        "cpu" => (),
        "vulkan" => devices.push(device("Vulkan 0", 5, 2)),
        "mixed" | "four" => {
            devices.extend([device("CUDA 0", 3, 2), device("Vulkan 1", 5, 2)]);
            if mode == "four" {
                devices.extend([device("CUDA 2", 4, 2), device("Vulkan 3", 6, 2)]);
            }
        }
        _ => return Err("usage: daflash-sim [cpu|vulkan|mixed|four]"),
    }
    let mut pool = Pool::default();
    let rows: Vec<_> = (0..4).map(|_| pool.admit().unwrap()).collect();
    assert!(pool.admit().is_none());
    let (first, end) = place(&devices, 0);
    let mut transfers = Transfers::default();
    for &id in &rows {
        transfers.need(first, 7, id, 4096);
    }
    pool.close(rows[1]);
    let next = pool.admit().unwrap();
    let committed = transfers
        .land(first, 7)
        .into_iter()
        .filter(|&id| pool.commit(id))
        .count();
    assert_eq!(committed, 3);
    assert_eq!(transfers.bytes_scheduled, 4096);
    assert_eq!(pool.slots[next.slot].committed, 0);
    // Inject a queue delay and congestion for the next independent work item.
    devices[first].ready = end + 20;
    let (after, finish) = place(&devices, 5);
    println!(
        "scenario={mode} active=4 transfer_events=1 logical_payload_bytes={} committed={committed} stale_rows=1",
        transfers.bytes_scheduled
    );
    println!(
        "first={} finish_tick={end} next={} next_finish_tick={finish}",
        devices[first].name, devices[after].name
    );
    Ok(())
}
fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() > 1 || run(args.first().map(String::as_str).unwrap_or("mixed")).is_err() {
        eprintln!("usage: daflash-sim [cpu|vulkan|mixed|four]");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_topologies_survive_slot_reuse() {
        for name in ["cpu", "vulkan", "mixed", "four"] {
            run(name).unwrap();
        }
    }
    #[test]
    fn residency_is_per_device_and_duplicate_completion_is_empty() {
        let mut t = Transfers::default();
        let id = Ticket { slot: 0, epoch: 1 };
        t.need(0, 7, id, 8);
        t.need(0, 7, id, 8);
        t.need(1, 7, id, 8);
        assert_eq!(t.land(0, 7).len(), 1);
        t.need(0, 7, id, 8);
        assert_eq!(t.bytes_scheduled, 16);
        assert!(t.land(0, 7).is_empty());
        assert_eq!(t.land(1, 7).len(), 1);
    }
    #[test]
    fn placement_prices_queue_and_shared_link() {
        let mut ds = [
            device("CPU", 10, 0),
            device("CUDA", 2, 2),
            device("Vulkan", 4, 2),
        ];
        assert_eq!(place(&ds, 0), (1, 4));
        ds[1].ready = 15;
        assert_eq!(place(&ds, 0), (2, 6));
        assert_eq!(place(&ds, 12), (0, 10));
    }
    #[test]
    fn stale_cancel_cannot_close_new_tenant() {
        let mut p = Pool::default();
        let old = p.admit().unwrap();
        p.close(old);
        let new = p.admit().unwrap();
        p.close(old);
        assert!(!p.commit(old));
        assert!(p.commit(new));
    }
}
