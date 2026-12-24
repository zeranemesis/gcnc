//! Persistent indexed reader. One handle per client. Prefetch has a separate
//! workspace and a bounded queue. Unverified bytes never enter the cache.
use crate::{collection::Index, mix};
use sha2::{Digest, Sha256};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    ffi::{c_char, CStr},
    fs::File,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

type R<T> = Result<T, String>;

const DEFAULT_CACHE_BYTES: usize =
    if cfg!(target_os = "android") || cfg!(target_pointer_width = "32") {
        8 << 20
    } else {
        16 << 20
    };
const MIN_CACHE_BYTES: usize = 1 << 20;
const MAX_CACHE_BYTES: usize = 512 << 20;
const MAX_CACHE_ENTRIES: usize = 1024;
static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn clear_last_error() {
    LAST_ERROR.with(|e| e.borrow_mut().clear());
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    LAST_ERROR.with(|e| *e.borrow_mut() = s);
}

fn read_raw_record(f: &mut File, idx: &Index, j: usize) -> R<Vec<u8>> {
    let r = &idx.records[j];
    let mut data = vec![0; r.size];
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        // Every seek_read supplies an absolute offset.
        let mut done = 0;
        while done < data.len() {
            let n = f
                .seek_read(&mut data[done..], r.at + done as u64)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("short payload".into());
            }
            done += n;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(&mut data, r.at)
            .map_err(|e| e.to_string())?;
    }
    #[cfg(not(any(windows, unix)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        f.seek(SeekFrom::Start(r.at)).map_err(|e| e.to_string())?;
        f.read_exact(&mut data).map_err(|e| e.to_string())?;
    }
    if Sha256::digest(&data)[..] != r.packed {
        return Err("packed checksum".into());
    }
    Ok(data)
}

fn block(f: &mut File, idx: &Index, j: usize, ws: &mut mix::Workspace, shared: &Shared) -> R<Vec<u8>> {
    cached_block(f, idx, j, ws, None, shared)
}
/// Blocks that several records refer to, for all the threads of a reader.
///
/// Files next to each other may have their data in many blocks, all of the same stretch of 64 MiB.
#[derive(Default)]
struct Shared(Mutex<Blocks>);
#[derive(Default)]
struct Blocks {
    /// Each with the time of its last use.
    list: HashMap<usize, (Arc<Vec<u8>>, u64)>,
    clock: u64,
}
const SHARED_BYTES: usize =
    if cfg!(target_os = "android") || cfg!(target_pointer_width = "32") { 72 << 20 } else { 96 << 20 };

impl Shared {
    fn get(&self, id: usize) -> Option<Arc<Vec<u8>>> {
        let mut all = self.0.lock().unwrap();
        all.clock += 1;
        let now = all.clock;
        all.list.get_mut(&id).map(|e| {
            e.1 = now;
            e.0.clone()
        })
    }
    fn insert(&self, id: usize, raw: Arc<Vec<u8>>) {
        let mut all = self.0.lock().unwrap();
        all.clock += 1;
        let now = all.clock;
        let blocks = &mut all.list;
        blocks.insert(id, (raw, now));
        let mut used: usize = blocks.values().map(|e| e.0.len()).sum();
        while used > SHARED_BYTES && blocks.len() > 1 {
            let oldest = *blocks.iter().min_by_key(|e| e.1 .1).unwrap().0;
            used -= blocks.remove(&oldest).unwrap().0.len();
        }
    }
    /// The blocks `ids`, each decoded once, several at a time.
    fn load(&self, f: &mut File, idx: &Index, ids: &[usize], ws: &mut mix::Workspace) -> R<HashMap<usize, Arc<Vec<u8>>>> {
        let mut out = HashMap::new();
        let mut missing = Vec::new();
        for &id in ids {
            if out.contains_key(&id) || missing.iter().any(|(j, _)| *j == id) {
                continue;
            }
            if let Some(raw) = self.get(id) {
                out.insert(id, raw);
                continue;
            }
            let packed = read_raw_record(f, idx, id)?;
            if matches!(packed.first(), Some(9 | 12 | 15 | 16 | 20 | 22 | 23 | 24)) {
                return Err("nested reference not allowed".into());
            }
            missing.push((id, packed));
        }
        let decode = |ws: &mut mix::Workspace, k: usize| -> R<Arc<Vec<u8>>> {
            let (id, packed): &(usize, Vec<u8>) = &missing[k];
            let r = &idx.records[*id];
            let raw = mix::decode(ws, packed, r.n)?;
            if Sha256::digest(&raw)[..] != r.raw {
                return Err("shared block checksum".into());
            }
            Ok(Arc::new(raw))
        };
        let decoded = if missing.len() == 1 {
            vec![decode(ws, 0)]
        } else {
            crate::format::parallel_map_with_state(
                missing.len(),
                crate::default_threads(),
                mix::Workspace::default,
                &decode,
            )
        };
        for ((id, _), raw) in missing.iter().zip(decoded) {
            let raw = raw?;
            self.insert(*id, raw.clone());
            out.insert(*id, raw);
        }
        Ok(out)
    }
}
fn cached_block(
    f: &mut File,
    idx: &Index,
    j: usize,
    ws: &mut mix::Workspace,
    cache: Option<&LruCache>,
    shared: &Shared,
) -> R<Vec<u8>> {
    let r = &idx.records[j];
    let data = read_raw_record(f, idx, j)?;
    let x = if matches!(data.first(), Some(20 | 22 | 23)) {
        let rid = crate::ncm::parse_base_ref(&data, j)?;
        let rr = &idx.records[rid];
        if rr.n.max(r.n) > crate::ncm::base_limit(data[0]) {
            return Err("oversized NCM base reference".into());
        }
        if let Some(raw) = cache.and_then(|c| c.get_slice(rid)) {
            mix::decode_ncm_base(ws, &data, raw, r.n)?
        } else {
            let base = shared.load(f, idx, &[rid], ws)?;
            mix::decode_ncm_base(ws, &data, &base[&rid], r.n)?
        }
    } else if matches!(data.first(), Some(15 | 16)) {
        let rid = crate::neural::reference(&data, j)?;
        let rr = &idx.records[rid];
        if rr.n > 1 << 20 || r.n > 1 << 20 {
            return Err("oversized temporal reference".into());
        }
        if let Some(raw) = cache.and_then(|c| c.get_slice(rid)) {
            crate::temporal::restore(&data, raw, r.n)?
        } else {
            let packed = read_raw_record(f, idx, rid)?;
            if !matches!(packed.first(), Some(0 | 14)) {
                return Err("invalid temporal base".into());
            }
            let raw = mix::decode(ws, &packed, rr.n)?;
            if Sha256::digest(&raw)[..] != rr.raw {
                return Err("temporal base checksum".into());
            }
            crate::temporal::restore(&data, &raw, r.n)?
        }
    } else if data.first() == Some(&12) {
        let rid = crate::neural::reference(&data, j)?;
        let rr = &idx.records[rid];
        if rr.n != r.n || r.n > 131072 {
            return Err("invalid neural base size".into());
        }
        let packed = read_raw_record(f, idx, rid)?;
        let raw = mix::decode(ws, &packed, r.n)?;
        if Sha256::digest(&raw)[..] != rr.raw {
            return Err("bad neural base".into());
        }
        crate::neural::restore_patch(&data, &raw, r.n)?
    } else if matches!(data.first(), Some(9 | 24)) {
        let rec = mix::parse_recipe(&data)?;
        if rec.parts.iter().any(|p| p.id >= j) {
            return Err("invalid recipe reference".into());
        }
        let ready = |id: usize| cache.and_then(|c| c.get_slice(id));
        let ids: Vec<usize> = rec.parts.iter().map(|p| p.id).filter(|&id| ready(id).is_none()).collect();
        let blocks = shared.load(f, idx, &ids, ws)?;
        let mut raw = Vec::with_capacity(rec.raw_len);
        for part in &rec.parts {
            let block = ready(part.id).or_else(|| blocks.get(&part.id).map(|b| &b[..])).ok_or("missing block")?;
            rec.append(&mut raw, part, block)?;
        }
        mix::finish_recipe(ws, &rec, &raw, r.n)?
    } else {
        mix::decode(ws, &data, r.n)?
    };
    if Sha256::digest(&x)[..] != r.raw {
        return Err("decoded checksum".into());
    }
    Ok(x)
}

/// O(1) amortized byte-bounded LRU cache keyed by record index.
pub(crate) struct LruCache {
    map: HashMap<usize, (Vec<u8>, u64)>,
    order: VecDeque<(usize, u64)>,
    used: usize,
    max_bytes: usize,
    tick: u64,
}

impl LruCache {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            used: 0,
            max_bytes: max_bytes.clamp(MIN_CACHE_BYTES, MAX_CACHE_BYTES),
            tick: 0,
        }
    }
    pub(crate) fn contains(&self, key: usize) -> bool {
        self.map.contains_key(&key)
    }
    pub(crate) fn get_slice(&self, key: usize) -> Option<&[u8]> {
        self.map.get(&key).map(|(v, _)| v.as_slice())
    }
    pub(crate) fn touch_and_get(&mut self, key: usize) -> Option<&[u8]> {
        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        if let Some((_, stamp)) = self.map.get_mut(&key) {
            *stamp = tick;
            self.order.push_back((key, tick));
            if self.order.len() > MAX_CACHE_ENTRIES * 4 {
                self.compact_order();
            }
            return self.map.get(&key).map(|(v, _)| v.as_slice());
        }
        None
    }
    pub(crate) fn remove(&mut self, key: usize) {
        if let Some((v, _)) = self.map.remove(&key) {
            self.used = self.used.saturating_sub(v.len());
        }
    }
    pub(crate) fn insert(&mut self, key: usize, data: Vec<u8>) {
        if self.map.contains_key(&key) {
            return;
        }
        let len = data.len();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        self.used += len;
        self.map.insert(key, (data, tick));
        self.order.push_back((key, tick));
        while (self.used > self.max_bytes || self.map.len() > MAX_CACHE_ENTRIES)
            && self.map.len() > 1
        {
            let Some((old_key, old_tick)) = self.order.pop_front() else {
                break;
            };
            if self
                .map
                .get(&old_key)
                .is_some_and(|(_, cur)| *cur == old_tick)
            {
                if let Some((evicted, _)) = self.map.remove(&old_key) {
                    self.used -= evicted.len();
                }
            }
        }
        if self.order.len() > MAX_CACHE_ENTRIES * 4 {
            self.compact_order();
        }
    }
    fn compact_order(&mut self) {
        self.order
            .retain(|&(k, t)| self.map.get(&k).is_some_and(|(_, cur)| *cur == t));
    }
}

// Decode independent compressed records from a single read concurrently.
// Each request owns its reply channel, so early errors cannot poison the next read.
#[cfg(any(windows, unix))]
type Demand = (usize, mpsc::SyncSender<R<Vec<u8>>>);
#[cfg(any(windows, unix))]
struct Worker {
    tx: Option<mpsc::SyncSender<Demand>>,
    handle: Option<std::thread::JoinHandle<()>>,
}
#[cfg(any(windows, unix))]
impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
#[cfg(any(windows, unix))]
fn workers(file: &File, index: &Arc<Index>, shared: &Arc<Shared>) -> Vec<Worker> {
    let mut pool = Vec::new();
    if &index.magic != b"GC14"
        && &index.magic != b"GC12"
        && &index.magic != b"GC11"
        && &index.magic != b"GC10"
        && &index.magic != b"GCA9"
        && &index.magic != b"GCA8"
        && &index.magic != b"GCA7"
    {
        return pool;
    }
    let count = crate::default_threads().saturating_sub(1).min(2);
    for _ in 0..count {
        let Ok(mut f) = file.try_clone() else { break };
        let (ix, shared) = (index.clone(), shared.clone());
        let (tx, rx) = mpsc::sync_channel::<Demand>(1);
        let Ok(handle) = std::thread::Builder::new()
            .name("gcnc-read".into())
            .spawn(move || {
                let mut ws = mix::Workspace::default();
                while let Ok((id, reply)) = rx.recv() {
                    let _ = reply.send(block(&mut f, &ix, id, &mut ws, &shared));
                }
            })
        else {
            break;
        };
        pool.push(Worker {
            tx: Some(tx),
            handle: Some(handle),
        });
    }
    pool
}
pub struct Reader {
    #[cfg(any(windows, unix))]
    workers: Vec<Worker>,
    f: File,
    ix: Arc<Index>,
    id: usize,
    starts: Vec<u64>,
    ws: mix::Workspace,
    lru: LruCache,
    shared: Arc<Shared>,
    last: u64,
    streak: usize,
    #[cfg(not(target_arch = "wasm32"))]
    ask: Option<mpsc::SyncSender<usize>>,
    #[cfg(not(target_arch = "wasm32"))]
    ready: Option<mpsc::Receiver<(usize, Vec<u8>)>>,
    #[cfg(not(target_arch = "wasm32"))]
    prefetch: Option<std::thread::JoinHandle<()>>,
    hits: usize,
    miss: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Reader {
    fn drop(&mut self) {
        // Close both channels first so the background worker unblocks whether it is
        // waiting on `inbox.recv()` or `send.send()`, then join it cleanly.
        drop(self.ask.take());
        drop(self.ready.take());
        if let Some(handle) = self.prefetch.take() {
            let _ = handle.join();
        }
    }
}

impl Reader {
    /// Lightweight metadata inspection without spawning any background thread.
    pub fn inspect_file(f: &mut File) -> R<Vec<(String, u64)>> {
        let ix = Index::load(f).map_err(|e| e.to_string())?;
        Ok(ix
            .files
            .iter()
            .enumerate()
            .map(|(i, (name, _))| (name.clone(), ix.game_size(i).unwrap_or(0)))
            .collect())
    }

    pub fn open(f: File, id: usize) -> R<Self> {
        Self::open_with_cache(f, id, DEFAULT_CACHE_BYTES)
    }

    pub fn open_with_cache(mut f: File, id: usize, cache_bytes: usize) -> R<Self> {
        let ix = Arc::new(Index::load(&mut f).map_err(|e| e.to_string())?);
        let list = &ix.files.get(id).ok_or("invalid game")?.1;
        let mut starts = Vec::with_capacity(list.len() + 1);
        starts.push(0);
        for &j in list {
            starts.push(starts.last().unwrap() + ix.records[j].n as u64);
        }
        let shared = Arc::new(Shared::default());
        #[cfg(not(target_arch = "wasm32"))]
        let (ask, ready, prefetch) = {
            let (ask, inbox) = mpsc::sync_channel::<usize>(1);
            let (send, ready) = mpsc::sync_channel(1);
            let mut background = f.try_clone().map_err(|e| e.to_string())?;
            let (copy, shared) = (ix.clone(), shared.clone());
            let handle = std::thread::Builder::new()
                .name("gcnc-prefetch".into())
                .spawn(move || {
                    let mut ws = mix::Workspace::default();
                    while let Ok(j) = inbox.recv() {
                        if let Ok(v) = block(&mut background, &copy, j, &mut ws, &shared) {
                            if send.send((j, v)).is_err() {
                                break;
                            }
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
            (Some(ask), Some(ready), Some(handle))
        };
        Ok(Self {
            #[cfg(any(windows, unix))]
            workers: workers(&f, &ix, &shared),
            f,
            ix,
            id,
            starts,
            ws: mix::Workspace::default(),
            lru: LruCache::new(cache_bytes),
            shared,
            last: 0,
            streak: 0,
            #[cfg(not(target_arch = "wasm32"))]
            ask,
            #[cfg(not(target_arch = "wasm32"))]
            ready,
            #[cfg(not(target_arch = "wasm32"))]
            prefetch,
            hits: 0,
            miss: 0,
        })
    }

    pub fn size(&self) -> u64 {
        *self.starts.last().unwrap()
    }

    pub fn name(&self) -> &str {
        &self.ix.files[self.id].0
    }

    pub fn read_at(&mut self, mut pos: u64, dst: &mut [u8]) -> R<usize> {
        if pos > self.size() {
            return Err("out of range".into());
        }
        let len = (self.size() - pos).min(dst.len() as u64) as usize;
        if len == 0 {
            return Ok(0);
        }
        self.streak = if self.last == pos {
            self.streak.saturating_add(1)
        } else {
            0
        };
        let mut i = self.starts.partition_point(|&x| x <= pos) - 1;
        #[cfg(any(windows, unix))]
        let mut pending = Vec::new();
        #[cfg(any(windows, unix))]
        if len >= 32768 && !self.workers.is_empty() {
            let mut primary = None;
            let ids = &self.ix.files[self.id].1;
            for k in i..ids.len().min(i + 32) {
                if self.starts[k] >= pos + len as u64 || pending.len() == self.workers.len() {
                    break;
                }
                let id = ids[k];
                let r = &self.ix.records[id];
                if !(8192..=131072).contains(&r.n) || r.size >= r.n || self.lru.contains(id) {
                    continue;
                }
                if primary.is_none() {
                    primary = Some(id);
                    continue;
                }
                if primary == Some(id) || pending.iter().any(|(j, _)| *j == id) {
                    continue;
                }
                let (tx, rx) = mpsc::sync_channel(1);
                if let Some(worker) = &self.workers[pending.len()].tx {
                    if worker.try_send((id, tx)).is_ok() {
                        pending.push((id, rx));
                    }
                }
            }
        }
        let mut n = 0;
        while n < len {
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ready) = &self.ready {
                while let Ok((id, v)) = ready.try_recv() {
                    self.lru.insert(id, v);
                }
            }
            let j = self.ix.files[self.id].1[i];
            if !self.lru.contains(j) {
                self.miss += 1;
                #[cfg(any(windows, unix))]
                let remote = pending
                    .iter()
                    .position(|(id, _)| *id == j)
                    .and_then(|k| pending.swap_remove(k).1.recv().ok());
                #[cfg(not(any(windows, unix)))]
                let remote: Option<R<Vec<u8>>> = None;
                let x = match remote {
                    Some(result) => result?,
                    None => {
                        let (ix, ws) = (&self.ix, &mut self.ws);
                        cached_block(&mut self.f, ix, j, ws, Some(&self.lru), &self.shared)?
                    }
                };
                self.lru.insert(j, x);
            } else {
                self.hits += 1;
            }
            let x = self.lru.touch_and_get(j).unwrap();
            let off = (pos - self.starts[i]) as usize;
            let take = (x.len() - off).min(len - n);
            dst[n..n + take].copy_from_slice(&x[off..off + take]);
            pos += take as u64;
            n += take;
            #[cfg(not(target_arch = "wasm32"))]
            if self.streak >= 2 && n == len {
                if let Some(&next) = self.ix.files[self.id].1.get(i + 1) {
                    if !self.lru.contains(next) {
                        if let Some(ask) = &self.ask {
                            let _ = ask.try_send(next);
                        }
                    }
                }
            }
            i += 1;
        }
        self.last = pos;
        Ok(n)
    }
}

pub fn bench(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut r = Reader::open(
        File::open(&a[2])?,
        a.get(3).map(|s| s.parse()).transpose()?.unwrap_or(0),
    )?;
    let mut buf = vec![0; 65536];
    let mut first = vec![];
    let mut warm = vec![];
    for j in 0..31 {
        let off = (r.size().saturating_sub(65536) / 62) * (2 * j + 1);
        let t = Instant::now();
        r.read_at(off, &mut buf)?;
        first.push(t.elapsed().as_micros());
        let t = Instant::now();
        r.read_at(off, &mut buf)?;
        warm.push(t.elapsed().as_micros());
    }
    first.sort();
    warm.sort();
    println!(
        "64 KiB median us: random {} repeated {} hits {} misses {}",
        first[15], warm[15], r.hits, r.miss
    );
    Ok(())
}

unsafe fn copy_cstr_out(src: &str, dst: *mut c_char, cap: u32) -> i32 {
    if dst.is_null() || cap == 0 {
        return -1;
    }
    let bytes = src.as_bytes();
    let copy_len = bytes.len().min((cap as usize).saturating_sub(1));
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, copy_len);
    *(dst.add(copy_len)) = 0;
    copy_len as i32
}

unsafe fn path_from_utf8(path: *const c_char) -> R<PathBuf> {
    if path.is_null() {
        return Err("null path".into());
    }
    let s = CStr::from_ptr(path)
        .to_str()
        .map_err(|_| "invalid UTF-8 path".to_string())?;
    Ok(PathBuf::from(s))
}

unsafe fn path_from_utf16(path: *const u16) -> R<PathBuf> {
    if path.is_null() {
        return Err("null path".into());
    }
    let mut len = 0usize;
    while *path.add(len) != 0 {
        len += 1;
        if len > 65536 {
            return Err("UTF-16 path too long".into());
        }
    }
    let slice = std::slice::from_raw_parts(path, len);
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        Ok(PathBuf::from(OsString::from_wide(slice)))
    }
    #[cfg(not(windows))]
    {
        let s = String::from_utf16(slice).map_err(|_| "invalid UTF-16 path".to_string())?;
        Ok(PathBuf::from(s))
    }
}

#[no_mangle]
pub extern "C" fn gcnc_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_last_error(dst: *mut c_char, cap: u32) -> i32 {
    std::panic::catch_unwind(|| LAST_ERROR.with(|e| copy_cstr_out(&e.borrow(), dst, cap)))
        .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_open_with_cache(
    path: *const c_char,
    id: u32,
    cache_bytes: u32,
) -> *mut Reader {
    clear_last_error();
    let res = std::panic::catch_unwind(|| -> R<*mut Reader> {
        let p = path_from_utf8(path)?;
        let f = File::open(&p).map_err(|e| e.to_string())?;
        let budget = if cache_bytes == 0 {
            DEFAULT_CACHE_BYTES
        } else {
            cache_bytes as usize
        };
        let r = Reader::open_with_cache(f, id as usize, budget)?;
        Ok(Box::into_raw(Box::new(r)))
    });
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("internal panic");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_open(path: *const c_char, id: u32) -> *mut Reader {
    gcnc_open_with_cache(path, id, 0)
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_open_utf16(path: *const u16, id: u32) -> *mut Reader {
    clear_last_error();
    let res = std::panic::catch_unwind(|| -> R<*mut Reader> {
        let p = path_from_utf16(path)?;
        let f = File::open(&p).map_err(|e| e.to_string())?;
        let r = Reader::open(f, id as usize)?;
        Ok(Box::into_raw(Box::new(r)))
    });
    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(e)) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("internal panic");
            std::ptr::null_mut()
        }
    }
}

/// Open a reader from an OS file descriptor on Unix/Android without taking
/// ownership of the caller's descriptor (duplicates the fd internally).
#[no_mangle]
pub unsafe extern "C" fn gcnc_open_fd(fd: i32, id: u32) -> *mut Reader {
    clear_last_error();
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        if fd < 0 {
            set_last_error("invalid file descriptor");
            return std::ptr::null_mut();
        }
        let res = std::panic::catch_unwind(|| -> R<*mut Reader> {
            let borrowed = File::from_raw_fd(fd);
            let cloned = borrowed.try_clone();
            std::mem::forget(borrowed);
            let f = cloned.map_err(|e| e.to_string())?;
            let r = Reader::open(f, id as usize)?;
            Ok(Box::into_raw(Box::new(r)))
        });
        match res {
            Ok(Ok(ptr)) => ptr,
            Ok(Err(e)) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
            Err(_) => {
                set_last_error("internal panic");
                std::ptr::null_mut()
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (fd, id);
        set_last_error("gcnc_open_fd is only supported on Unix/Android");
        std::ptr::null_mut()
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_size(p: *const Reader) -> u64 {
    p.as_ref().map(Reader::size).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_read(p: *mut Reader, off: u64, dst: *mut u8, len: u32) -> i64 {
    clear_last_error();
    if dst.is_null() || p.is_null() || len > 0x40000000 {
        set_last_error("invalid read arguments");
        return -1;
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (*p).read_at(off, std::slice::from_raw_parts_mut(dst, len as usize))
    }));
    match res {
        Ok(Ok(n)) => n as i64,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_close(p: *mut Reader) {
    if !p.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(Box::from_raw(p));
        }));
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_game_count(path: *const c_char) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(|| -> R<i32> {
        let p = path_from_utf8(path)?;
        let mut f = File::open(&p).map_err(|e| e.to_string())?;
        let games = Reader::inspect_file(&mut f)?;
        i32::try_from(games.len()).map_err(|_| "game count overflow".into())
    });
    match res {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_game_name(
    path: *const c_char,
    id: u32,
    dst: *mut c_char,
    cap: u32,
) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(|| -> R<i32> {
        let p = path_from_utf8(path)?;
        let mut f = File::open(&p).map_err(|e| e.to_string())?;
        let games = Reader::inspect_file(&mut f)?;
        let (name, _) = games.get(id as usize).ok_or("invalid game")?;
        Ok(copy_cstr_out(name, dst, cap))
    });
    match res {
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("internal panic");
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn gcnc_verify(path: *const c_char, expected_sha256: *const c_char) -> i32 {
    clear_last_error();
    let res = std::panic::catch_unwind(|| -> R<()> {
        let p = path_from_utf8(path)?;
        let expected = if expected_sha256.is_null() {
            None
        } else {
            let s = CStr::from_ptr(expected_sha256)
                .to_str()
                .map_err(|_| "invalid UTF-8 hash".to_string())?;
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        };
        let mut f = File::open(&p).map_err(|e| e.to_string())?;
        crate::integrity::verify_file(&mut f, expected).map_err(|e| e.to_string())?;
        Ok(())
    });
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            set_last_error(e);
            -1
        }
        Err(_) => {
            set_last_error("internal panic");
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn c_abi_and_lru_cache_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("sample.3ds");
        let arc = d.path().join("sample.gcnc");
        let mut x: Vec<u8> = (0..131072usize)
            .map(|i| ((i.wrapping_mul(53) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        x[256..260].copy_from_slice(b"NCSD");
        std::fs::write(&src, &x).unwrap();
        let args = vec![
            "gcnc".into(),
            "auto".into(),
            src.display().to_string(),
            arc.display().to_string(),
            "2".into(),
        ];
        crate::collection::run(&args).unwrap();

        let cpath = CString::new(arc.to_string_lossy().as_bytes()).unwrap();
        let wpath: Vec<u16> = arc
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();

        unsafe {
            let ver = CStr::from_ptr(gcnc_version()).to_str().unwrap();
            assert_eq!(ver, env!("CARGO_PKG_VERSION"));
            assert_eq!(gcnc_game_count(cpath.as_ptr()), 1);
            let mut name_buf = [0 as c_char; 64];
            let nlen = gcnc_game_name(cpath.as_ptr(), 0, name_buf.as_mut_ptr(), 64);
            assert!(nlen > 0);
            assert_eq!(
                CStr::from_ptr(name_buf.as_ptr()).to_str().unwrap(),
                "sample.3ds"
            );
            assert_eq!(gcnc_verify(cpath.as_ptr(), std::ptr::null()), 0);

            // Open via UTF-8 with custom cache and via UTF-16
            for h in [
                gcnc_open_with_cache(cpath.as_ptr(), 0, 2 << 20),
                gcnc_open_utf16(wpath.as_ptr(), 0),
            ] {
                assert!(!h.is_null());
                assert_eq!(gcnc_size(h), x.len() as u64);
                let mut out = vec![0u8; 4096];
                for &off in &[0u64, 4096, 8192, 65536, (x.len() - 123) as u64] {
                    let want = out.len().min(x.len() - off as usize);
                    let got = gcnc_read(h, off, out.as_mut_ptr(), out.len() as u32);
                    assert_eq!(got as usize, want);
                    assert_eq!(&out[..want], &x[off as usize..off as usize + want]);
                }
                gcnc_close(h);
            }

            // Error diagnostics via gcnc_last_error
            let bad = gcnc_open(cpath.as_ptr(), 99);
            assert!(bad.is_null());
            let mut err_buf = [0 as c_char; 128];
            let elen = gcnc_last_error(err_buf.as_mut_ptr(), 128);
            assert!(elen > 0);
            let emsg = CStr::from_ptr(err_buf.as_ptr()).to_str().unwrap();
            assert!(emsg.contains("invalid game"), "unexpected error: {emsg}");
        }
    }
}
