//! Zero-overhead per-script & per-ESP/ESM timing probe for `nvforever::deep_probe`.
//!
//! When inactive (the default), [`is_active`] executes a single relaxed atomic load and
//! performs zero allocations, locks, or `Instant::now()` calls.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// One script's accumulated timing over the current frame.
#[derive(Clone, Debug)]
pub struct ScriptFrameSample {
    pub form_id: u32,
    /// `<plugin>|<owner label>` from [`crate::data::Compiled::shared_key`].
    pub key: Arc<str>,
    pub self_ns: u64,
    pub incl_ns: u64,
    pub calls: u64,
    pub max_call_ns: u64,
}

static FRAME_SAMPLES: OnceLock<Mutex<HashMap<u32, ScriptFrameSample>>> = OnceLock::new();

fn samples_map() -> &'static Mutex<HashMap<u32, ScriptFrameSample>> {
    FRAME_SAMPLES.get_or_init(|| Mutex::new(HashMap::new()))
}

thread_local! {
    /// Stack of accumulated child script nanoseconds for nested/re-entrant script invocations,
    /// allowing exact `self_ns = incl_ns - child_ns` attribution.
    static CHILD_NS_STACK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Enables or disables script timing capture globally.
pub fn set_active(on: bool) {
    ACTIVE.store(on, Ordering::Release);
    if !on {
        if let Ok(mut map) = samples_map().lock() {
            map.clear();
        }
    }
}

/// Fast check used at the `Game::run_blocks` entry point.
#[inline(always)]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// RAII timer for a single script invocation (`Game::run_blocks`).
pub struct ScriptGuard {
    form_id: u32,
    key: Arc<str>,
    started: Instant,
}

impl ScriptGuard {
    #[inline]
    pub fn enter(form_id: u32, key: &Arc<str>) -> Option<Self> {
        if !is_active() {
            return None;
        }
        CHILD_NS_STACK.with(|s| s.borrow_mut().push(0));
        Some(Self {
            form_id,
            key: Arc::clone(key),
            started: Instant::now(),
        })
    }
}

impl Drop for ScriptGuard {
    fn drop(&mut self) {
        let incl_ns = self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let child_ns = CHILD_NS_STACK.with(|s| {
            let mut st = s.borrow_mut();
            let c = st.pop().unwrap_or(0);
            if let Some(parent) = st.last_mut() {
                *parent = parent.saturating_add(incl_ns);
            }
            c
        });
        let self_ns = incl_ns.saturating_sub(child_ns);

        let mut map = samples_map().lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(self.form_id).or_insert_with(|| ScriptFrameSample {
            form_id: self.form_id,
            key: Arc::clone(&self.key),
            self_ns: 0,
            incl_ns: 0,
            calls: 0,
            max_call_ns: 0,
        });
        entry.self_ns = entry.self_ns.saturating_add(self_ns);
        entry.incl_ns = entry.incl_ns.saturating_add(incl_ns);
        entry.calls += 1;
        if self_ns > entry.max_call_ns {
            entry.max_call_ns = self_ns;
        }
    }
}

/// Drains all script timing samples accumulated since the previous frame.
pub fn drain_frame() -> Vec<ScriptFrameSample> {
    let mut map = samples_map().lock().unwrap_or_else(|e| e.into_inner());
    if map.is_empty() {
        return Vec::new();
    }
    map.drain().map(|(_, v)| v).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn nested_guards_split_self_and_inclusive_time() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_active(true);
        let _ = drain_frame();
        let outer_k: Arc<str> = Arc::from("FalloutNV.esm|OuterQuest");
        let inner_k: Arc<str> = Arc::from("MyMod.esp|InnerScript");
        {
            let _g1 = ScriptGuard::enter(0x0001_0001, &outer_k);
            std::thread::sleep(std::time::Duration::from_millis(2));
            {
                let _g2 = ScriptGuard::enter(0x0500_0002, &inner_k);
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
        }
        let rows = drain_frame();
        set_active(false);
        let outer = rows.iter().find(|r| r.form_id == 0x0001_0001).expect("outer sample");
        let inner = rows.iter().find(|r| r.form_id == 0x0500_0002).expect("inner sample");
        assert_eq!(outer.calls, 1);
        assert_eq!(inner.calls, 1);
        assert!(outer.incl_ns >= outer.self_ns + inner.incl_ns.saturating_sub(50_000));
        assert!(inner.self_ns > 0);
    }

    #[test]
    fn inactive_probe_records_nothing() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_active(false);
        let k: Arc<str> = Arc::from("FalloutNV.esm|IdleScript");
        assert!(ScriptGuard::enter(0x0002_0002, &k).is_none());
        assert!(drain_frame().is_empty());
    }
}
