//! Pins for the copy-back front door: which host states count as writes,
//! and how a Map is sorted before any texture is looked at.

use super::*;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn hold() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn map_count(slot: usize) -> u64 {
    TALLY.get(slot)
}

#[test]
fn write_states_are_exactly_the_five_write_bits() {
    let expected = [2u32, 3, 4, 10, 12];
    for bit in 0..32u32 {
        assert_eq!(writes(1 << bit), expected.contains(&bit), "bit {bit}");
    }
    assert!(!writes(0));
    // Read states mixed with one write state still write.
    assert!(writes(0x1 | 0x40 | 0x80 | 0x800 | 0x400));
    assert!(!writes(
        0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x800 | 0x2000
    ));
    assert!(writes(u32::MAX));
}

/// A fake `rage_tex_lock` (64 bytes) whose +0x30 names `object`, and an
/// object whose +0x20 names `resource`.
struct FakeLock {
    lock: [u8; 64],
    object: [u8; 64],
}

impl FakeLock {
    fn new(resource: usize, mode: u8, with_object: bool) -> Box<Self> {
        let mut me = Box::new(FakeLock {
            lock: [0; 64],
            object: [0; 64],
        });
        me.object[0x20..0x28].copy_from_slice(&resource.to_le_bytes());
        let object = if with_object {
            me.object.as_ptr() as usize
        } else {
            0
        };
        me.lock[0x30..0x38].copy_from_slice(&object.to_le_bytes());
        me.lock[0x3C] = mode;
        me
    }

    fn out(&mut self) -> *mut *mut u8 {
        self.lock.as_mut_ptr().cast()
    }
}

#[test]
fn maps_that_are_not_read_locks_keep_title_memory() {
    let _g = hold();
    let resource = 0x1234_5678usize as crate::object::This;

    // No out pointer: no lock, mode unknown.
    let before = map_count(MAPS_UNKNOWN_LOCK);
    assert_eq!(
        map_target(resource, std::ptr::null(), std::ptr::null_mut()),
        None
    );
    assert_eq!(map_count(MAPS_UNKNOWN_LOCK), before + 1);

    // A lock that names no texture object.
    let mut fake = FakeLock::new(resource as usize, 1, false);
    let before = map_count(MAPS_UNKNOWN_LOCK);
    assert_eq!(map_target(resource, std::ptr::null(), fake.out()), None);
    assert_eq!(map_count(MAPS_UNKNOWN_LOCK), before + 1);

    // A lock over another resource.
    let mut fake = FakeLock::new(0x9999_0000, 1, true);
    let before = map_count(MAPS_UNKNOWN_LOCK);
    assert_eq!(map_target(resource, std::ptr::null(), fake.out()), None);
    assert_eq!(map_count(MAPS_UNKNOWN_LOCK), before + 1);

    // Locks of this resource in every mode but read.
    for mode in [0u8, 2, 3, 4, 5, 9] {
        let mut fake = FakeLock::new(resource as usize, mode, true);
        let (no_lock, write, read) = (
            map_count(MAPS_UNKNOWN_LOCK),
            map_count(MAPS_MAY_WRITE),
            map_count(MAPS_READ),
        );
        assert_eq!(
            map_target(resource, std::ptr::null(), fake.out()),
            None,
            "mode {mode}"
        );
        assert_eq!(map_count(MAPS_MAY_WRITE), write + 1, "mode {mode}");
        assert_eq!(map_count(MAPS_UNKNOWN_LOCK), no_lock, "mode {mode}");
        assert_eq!(map_count(MAPS_READ), read, "mode {mode}");
    }
}

#[test]
fn ran_with_no_backs_does_nothing() {
    ran(Vec::new());
}
