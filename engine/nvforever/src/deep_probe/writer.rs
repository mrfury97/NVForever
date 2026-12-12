//! Non-blocking background writer for the standalone Performance Probe (`deep_probe`).
//!
//! All disk I/O (`frames.csv`, timed reports, live autosaves, sweep reports) runs on a single
//! dedicated background thread (`nvf-deep-probe-writer`) fed through a bounded channel so the
//! main and render threads never block on the filesystem. Full frame rings drop records rather
//! than stalling the game.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

/// Maximum bytes before `frames.csv` rotates to `frames.1.csv` (bounded disk usage: <= 128 MiB).
pub const FRAMES_CAP_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum buffered messages between game threads and the writer thread.
const CHANNEL_CAP: usize = 16_384;

/// Flag bits stored on [`FrameRec::flags`].
pub const FLAG_SPIKE: u8 = 1 << 0;
pub const FLAG_LOADING: u8 = 1 << 1;

/// One frame's compact telemetry record streamed to `frames.csv`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameRec {
    pub frame: u32,
    pub ms: f32,
    pub main_ms: f32,
    pub render_ms: f32,
    pub wait_ms: f32,
    pub gpu_ms: f32,
    pub script_ms: f32,
    pub probe_ms: f32,
    pub new_pipelines: u32,
    pub flags: u8,
}

enum WriterMsg {
    OpenFrames(PathBuf),
    CloseFrames,
    Frame(FrameRec),
    WriteAtomic { path: PathBuf, text: String },
    Flush(mpsc::SyncSender<()>),
}

struct WriterHandle {
    tx: mpsc::SyncSender<WriterMsg>,
    dropped: Arc<AtomicU64>,
}

static WRITER: OnceLock<Mutex<Option<WriterHandle>>> = OnceLock::new();
static STARTED: AtomicBool = AtomicBool::new(false);

fn slot() -> &'static Mutex<Option<WriterHandle>> {
    WRITER.get_or_init(|| Mutex::new(None))
}

/// Ensures the background writer thread is running. Lazily spawned on first capture/live/sweep.
pub fn ensure_started() -> bool {
    if STARTED.load(Ordering::Acquire) {
        return true;
    }
    let mut guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        STARTED.store(true, Ordering::Release);
        return true;
    }
    let (tx, rx) = mpsc::sync_channel::<WriterMsg>(CHANNEL_CAP);
    let dropped = Arc::new(AtomicU64::new(0));
    let spawned = thread::Builder::new()
        .name("nvf-deep-probe-writer".into())
        .spawn(move || writer_loop(rx));
    match spawned {
        Ok(_) => {
            *guard = Some(WriterHandle { tx, dropped });
            STARTED.store(true, Ordering::Release);
            true
        }
        Err(_) => false,
    }
}

/// Number of `frames.csv` records dropped because the disk could not keep up.
pub fn dropped_frames() -> u64 {
    let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map_or(0, |h| h.dropped.load(Ordering::Relaxed))
}

/// Opens a new `frames.csv` at `path` (creating parent directories as needed).
pub fn open_frames(path: PathBuf) {
    if !ensure_started() {
        return;
    }
    let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_ref() {
        h.dropped.store(0, Ordering::Relaxed);
        let _ = h.tx.try_send(WriterMsg::OpenFrames(path));
    }
}

/// Closes any open `frames.csv`.
pub fn close_frames() {
    if !STARTED.load(Ordering::Acquire) {
        return;
    }
    let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_ref() {
        let _ = h.tx.try_send(WriterMsg::CloseFrames);
    }
}

/// Enqueues one frame record without blocking; increments dropped count if full.
pub fn push_frame(rec: FrameRec) {
    if !STARTED.load(Ordering::Acquire) {
        return;
    }
    let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_ref() {
        if h.tx.try_send(WriterMsg::Frame(rec)).is_err() {
            h.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Posts an atomic UTF-8 file write to the background writer thread.
pub fn write_atomic_async(path: PathBuf, text: String) {
    if !ensure_started() {
        let _ = write_file_atomic(&path, &text);
        return;
    }
    let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_ref() {
        if let Err(mpsc::TrySendError::Full(WriterMsg::WriteAtomic { path, text })) =
            h.tx.try_send(WriterMsg::WriteAtomic { path, text })
        {
            // Report writes are small and infrequent; fall back to synchronous write if ring full.
            let _ = write_file_atomic(&path, &text);
        }
    }
}

/// Waits up to `timeout` for all queued writer jobs and frames to flush to disk.
pub fn flush(timeout: Duration) {
    if !STARTED.load(Ordering::Acquire) {
        return;
    }
    let deadline = std::time::Instant::now() + timeout;
    let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
    let mut msg = Some(WriterMsg::Flush(done_tx));
    loop {
        let res = {
            let guard = slot().lock().unwrap_or_else(|e| e.into_inner());
            let Some(h) = guard.as_ref() else { return };
            h.tx.try_send(msg.take().expect("flush msg"))
        };
        match res {
            Ok(()) => break,
            Err(mpsc::TrySendError::Full(m)) => {
                msg = Some(m);
                if std::time::Instant::now() >= deadline {
                    return;
                }
                thread::sleep(Duration::from_millis(1));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return,
        }
    }
    let rem = deadline.saturating_duration_since(std::time::Instant::now());
    let _ = done_rx.recv_timeout(rem);
}

/// Writes `text` to `path` via a sibling `.tmp` file + rename so readers never see a partial file.
pub fn write_file_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(text.as_bytes())?;
        f.flush()?;
    }
    if fs::rename(&tmp_path, path).is_err() {
        // On Windows, `rename` can fail if destination exists and is temporarily locked; replace cleanly.
        let _ = fs::remove_file(path);
        fs::rename(&tmp_path, path)?;
    }
    Ok(())
}

struct FramesOut {
    path: PathBuf,
    writer: BufWriter<File>,
    bytes: u64,
    cap: u64,
}

impl FramesOut {
    fn open(path: PathBuf, cap: u64) -> Option<Self> {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let file = File::create(&path).ok()?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        let header = "frame,ms,main_ms,render_ms,wait_ms,gpu_ms,script_ms,probe_ms,new_pipelines,flags\n";
        let _ = writer.write_all(header.as_bytes());
        Some(Self {
            path,
            writer,
            bytes: header.len() as u64,
            cap,
        })
    }

    fn write_rec(&mut self, r: &FrameRec) {
        let line = format!(
            "{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}\n",
            r.frame,
            r.ms,
            r.main_ms,
            r.render_ms,
            r.wait_ms,
            r.gpu_ms,
            r.script_ms,
            r.probe_ms,
            r.new_pipelines,
            r.flags
        );
        if self.writer.write_all(line.as_bytes()).is_ok() {
            self.bytes = self.bytes.saturating_add(line.len() as u64);
        }
        if self.bytes >= self.cap {
            self.rotate();
        }
    }

    fn rotate(&mut self) {
        let _ = self.writer.flush();
        let rotated = rotated_path(&self.path);
        let _ = fs::remove_file(&rotated);
        let _ = fs::rename(&self.path, &rotated);
        if let Some(next) = Self::open(self.path.clone(), self.cap) {
            *self = next;
        }
    }

    fn flush(&mut self) {
        let _ = self.writer.flush();
    }
}

fn rotated_path(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(stem) = s.strip_suffix(".csv") {
        PathBuf::from(format!("{stem}.1.csv"))
    } else {
        PathBuf::from(format!("{s}.1"))
    }
}

fn writer_loop(rx: mpsc::Receiver<WriterMsg>) {
    let mut frames: Option<FramesOut> = None;
    let mut dirty_frames = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(msg) => match msg {
                WriterMsg::OpenFrames(path) => {
                    if let Some(mut f) = frames.take() {
                        f.flush();
                    }
                    frames = FramesOut::open(path, FRAMES_CAP_BYTES);
                    dirty_frames = false;
                }
                WriterMsg::CloseFrames => {
                    if let Some(mut f) = frames.take() {
                        f.flush();
                    }
                    dirty_frames = false;
                }
                WriterMsg::Frame(rec) => {
                    if let Some(f) = frames.as_mut() {
                        f.write_rec(&rec);
                        dirty_frames = true;
                    }
                }
                WriterMsg::WriteAtomic { path, text } => {
                    if let Some(f) = frames.as_mut() {
                        if dirty_frames {
                            f.flush();
                            dirty_frames = false;
                        }
                    }
                    let _ = write_file_atomic(&path, &text);
                }
                WriterMsg::Flush(done) => {
                    if let Some(f) = frames.as_mut() {
                        f.flush();
                        dirty_frames = false;
                    }
                    let _ = done.send(());
                }
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if dirty_frames {
                    if let Some(f) = frames.as_mut() {
                        f.flush();
                    }
                    dirty_frames = false;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(mut f) = frames.take() {
                    f.flush();
                }
                break;
            }
        }
    }
}

/// Copies UTF-8 text to the OS clipboard (Windows `CF_UNICODETEXT`).
#[cfg(windows)]
pub fn copy_to_clipboard(text: &str) -> bool {
    const CF_UNICODETEXT: u32 = 13;
    const GMEM_MOVEABLE: u32 = 0x0002;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(hwnd_new_owner: *mut std::ffi::c_void) -> i32;
        fn EmptyClipboard() -> i32;
        fn SetClipboardData(format: u32, mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn CloseClipboard() -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalAlloc(flags: u32, bytes: usize) -> *mut std::ffi::c_void;
        fn GlobalLock(mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn GlobalUnlock(mem: *mut std::ffi::c_void) -> i32;
        fn GlobalFree(mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    }

    let utf16: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = utf16.len() * std::mem::size_of::<u16>();

    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return false;
        }
        let _ = EmptyClipboard();
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            let _ = CloseClipboard();
            return false;
        }
        let dst = GlobalLock(hmem) as *mut u16;
        if dst.is_null() {
            let _ = GlobalFree(hmem);
            let _ = CloseClipboard();
            return false;
        }
        std::ptr::copy_nonoverlapping(utf16.as_ptr(), dst, utf16.len());
        let _ = GlobalUnlock(hmem);
        let ok = !SetClipboardData(CF_UNICODETEXT, hmem).is_null();
        if !ok {
            let _ = GlobalFree(hmem);
        }
        let _ = CloseClipboard();
        ok
    }
}

#[cfg(not(windows))]
pub fn copy_to_clipboard(_text: &str) -> bool {
    false
}

/// Returns the logs directory `<EngineHome>\DeepProbe-Logs` (falling back to `./DeepProbe-Logs`).
pub fn logs_dir() -> PathBuf {
    fnv_install::EngineHome::default_root()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("DeepProbe-Logs")
}

/// Formats a compact local-ish timestamp (`YYYYMMDD_HHMMSS` UTC) safe for filenames.
pub fn timestamp_slug() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, m, d, hh, mm, ss) = unix_secs_to_ymd_hms(secs);
    format!("{y:04}{m:02}{d:02}_{hh:02}{mm:02}{ss:02}")
}

fn unix_secs_to_ymd_hms(secs: u64) -> (i32, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = (rem / 3_600) as u32;
    let mm = ((rem % 3_600) / 60) as u32;
    let ss = (rem % 60) as u32;
    // Civil date from Unix epoch days (Howard Hinnant algorithm).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as i32, m, d, hh, mm, ss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_out_rotates_past_cap() {
        let dir = std::env::temp_dir().join(format!("nvf_deep_probe_rot_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let csv = dir.join("frames.csv");
        let mut out = FramesOut::open(csv.clone(), 160).expect("open frames.csv");
        for i in 0..8u32 {
            out.write_rec(&FrameRec {
                frame: i,
                ms: 10.5,
                main_ms: 4.1,
                render_ms: 3.2,
                wait_ms: 0.5,
                gpu_ms: 5.1,
                script_ms: 0.2,
                probe_ms: 0.05,
                new_pipelines: 0,
                flags: 0,
            });
        }
        out.flush();
        assert!(csv.exists(), "active frames.csv exists");
        assert!(dir.join("frames.1.csv").exists(), "rotated frames.1.csv exists");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_file_atomic_replaces_existing() {
        let dir = std::env::temp_dir().join(format!("nvf_deep_probe_atom_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let p = dir.join("report.txt");
        write_file_atomic(&p, "first").unwrap();
        write_file_atomic(&p, "second").unwrap();
        assert_eq!(fs::read_to_string(&p).unwrap(), "second");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unix_date_conversion_matches_epoch() {
        assert_eq!(unix_secs_to_ymd_hms(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(unix_secs_to_ymd_hms(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    }
}
