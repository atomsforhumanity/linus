//! Run-time compilation of CUDA C++ with NVRTC, cached in memory and on disk.
//!
//! Kernels are compiled for the architecture of the open device: a CUBIN for `sm_XY` when the
//! loaded NVRTC knows it, otherwise PTX for the newest `compute_XY` it knows, which the driver
//! JIT-compiles forward. The cache key is the SHA-256 of the source, the options, the target
//! and the NVRTC version, so a changed kernel, option or toolkit never reuses a stale binary.
//! Sources are self-contained (headers are pasted in by the caller), so the hash covers
//! everything the compiler sees.
//!
//! Disk cache: the directory the caller opens the device with (linus's `backend.kernel_cache`;
//! None: memory only), by default [`default_cache_dir`]: `$LINUS_GPU_CACHE` if set (`off`
//! disables it), else `$XDG_CACHE_HOME/linus/gpu-kernels`, else `~/.cache/linus/gpu-kernels`
//! (the default of linus's `backend.kernel_cache: auto`); one file per kernel,
//! `<target>/<hash>.cubin` or `.ptx`, written to a temporary name and renamed, so concurrent
//! processes never see a partial file. A file that fails to load is recompiled.
//!
//! Batches ([`KernelCache::batch`]): the kernels an engine's setup asks for are compiled together.
//! Within a batch, a module in neither cache is queued (its kernels are handed out unloaded), and
//! the queue compiles when the batch ends, several modules at a time on the current rayon pool, the
//! longest sources first; a queued kernel the batch needs earlier (a launch) compiles its module on
//! the spot. However many batches run at once (on several threads), the cache compiles at most
//! [`KernelCache::set_compile_threads`] modules at a time: every compile takes one of that many
//! slots. NVRTC programs are
//! independent, and each module is compiled from the same source and options under the same key as
//! outside a batch, so the images are the same bytes: only the wall time changes.
//!
//! Deferred batches ([`KernelCache::deferring`]): the batches ending on a thread inside such a
//! scope leave their queue for [`KernelCache::compile_deferred`], which another thread calls later
//! on its own pool (the SCF's device J/K setup runs on its share of the threads beside the host's
//! setup; its kernels then compile on all of them). A deferred kernel launched before that
//! compiles the whole deferred queue on the spot.
//!
//! Source dump (a debugging aid, e.g. for a manifest of the kernel sources a run compiled):
//! with `$LINUS_GPU_KERNEL_DUMP` set to a directory, the first request of each module in a
//! process also writes `<hash>.cu` (the assembled source the compiler sees) and `<hash>.json`
//! (module name, options, target, NVRTC version, the source's SHA-256) there, `<hash>` being
//! the cache key. Read once when the cache is created; without it nothing is written.

use crate::error::GpuError;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::{result as nv, sys as nvsys, Ptx};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::collections::HashSet;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::thread::ThreadId;
use std::time::Instant;

/// Options every kernel is compiled with: C++17, FMA contraction on (FP64 results are
/// correctly rounded per operation either way; FMA only removes roundings), line info for
/// Nsight Compute source views.
pub const BASE_OPTIONS: &[&str] = &["--std=c++17", "--fmad=true", "-lineinfo"];

/// What the cache compiles to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// `sm_XY` binary.
    Cubin(u32),
    /// `sm_XYa` binary: the architecture-specific features of `sm_XY` (e.g. sm_90a's register
    /// hand-over, `setmaxnreg`), for that architecture alone.
    CubinArchSpecific(u32),
    /// `compute_XY` PTX for the driver to JIT.
    Ptx(u32),
}

impl Target {
    pub fn arch_option(&self) -> String {
        format!("--gpu-architecture={}", self.tag())
    }

    fn tag(&self) -> String {
        match self {
            Target::Cubin(a) => format!("sm_{a}"),
            Target::CubinArchSpecific(a) => format!("sm_{a}a"),
            Target::Ptx(a) => format!("compute_{a}"),
        }
    }

    fn is_cubin(&self) -> bool {
        !matches!(self, Target::Ptx(_))
    }
}

/// Counters of the cache (for tests and reports).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheStats {
    pub memory_hits: usize,
    pub disk_hits: usize,
    pub compiled: usize,
    /// The compiles' own seconds, summed (above the wall time when several ran at once).
    pub compile_seconds: f64,
    /// The most compiles that ran at once.
    pub peak_compiles: usize,
    /// The images of the modules loaded so far (bytes; each module once): the driver keeps a
    /// host copy of each and adds its functions' data as they load, which the memory plan counts
    /// (`linus::driver::needs`' device kernels).
    pub loaded_bytes: usize,
}

/// Compiled modules of one device.
pub struct KernelCache {
    ctx: Arc<CudaContext>,
    target: Target,
    nvrtc_version: (i32, i32),
    dir: Option<PathBuf>,
    /// `$LINUS_GPU_KERNEL_DUMP` (module docs).
    dump: Option<PathBuf>,
    modules: Mutex<HashMap<[u8; 32], Arc<CudaModule>>>,
    stats: Mutex<CacheStats>,
    /// The batch open on each thread ([`KernelCache::batch`]).
    batches: Mutex<HashMap<ThreadId, Batch>>,
    /// The most modules compiled at once ([`KernelCache::set_compile_threads`]).
    compile_threads: AtomicUsize,
    /// The compiles running now (at most `compile_threads`: [`KernelCache::compile_slot`]).
    running: Mutex<usize>,
    slot_free: Condvar,
    /// The threads whose batches defer their queue ([`KernelCache::deferring`]).
    deferring: Mutex<HashSet<ThreadId>>,
    /// The deferred batches' queue ([`KernelCache::compile_deferred`]).
    deferred: Mutex<Deferred>,
}

/// The queue the deferred batches left: their modules (once per key) and their kernels, held weakly
/// (a kernel its engine dropped, a declined setup's, compiles nothing).
#[derive(Default)]
struct Deferred {
    modules: Vec<Arc<Queued>>,
    by_key: HashMap<[u8; 32], Arc<Queued>>,
    kernels: Vec<Weak<QueuedKernel>>,
}

/// A poisoned lock's data is still consistent here (maps and counters, each updated in one
/// statement), so a panic elsewhere does not stop the cache.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the compiler is given for one module, and where its image is kept.
struct Job {
    name: String,
    src: String,
    opts: Vec<String>,
    target: Target,
    key: [u8; 32],
    path: Option<PathBuf>,
}

/// A module a batch queued: its compile job until the module is loaded (its source then
/// dropped), its image (or NVRTC's error) once compiled, the module once loaded. The image's lock
/// is held while it compiles and loads, so a module compiles once.
pub(crate) struct Queued {
    key: [u8; 32],
    name: String,
    target: Target,
    src_len: usize,
    job: Mutex<Option<Job>>,
    image: Mutex<Option<Result<Vec<u8>, GpuError>>>,
    module: OnceLock<Arc<CudaModule>>,
}

impl Queued {
    fn new(job: Job) -> Self {
        Queued {
            key: job.key,
            name: job.name.clone(),
            target: job.target.clone(),
            src_len: job.src.len(),
            job: Mutex::new(Some(job)),
            image: Mutex::new(None),
            module: OnceLock::new(),
        }
    }
}

/// One of the cache's compile slots ([`KernelCache::compile_slot`]), given back when dropped.
struct CompileSlot<'a>(&'a KernelCache);

impl Drop for CompileSlot<'_> {
    fn drop(&mut self) {
        *lock(&self.0.running) -= 1;
        self.0.slot_free.notify_one();
    }
}

/// A kernel of a queued module: its function once the module is loaded, and the dynamic shared
/// memory it was allowed before that (set on the function when it is loaded).
pub(crate) struct QueuedKernel {
    module: Arc<Queued>,
    entry: String,
    f: OnceLock<CudaFunction>,
    max_dynamic_shared: Mutex<Option<u32>>,
}

impl std::fmt::Debug for QueuedKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedKernel")
            .field("module", &self.module.name)
            .field("entry", &self.entry)
            .field("loaded", &self.f.get().is_some())
            .finish()
    }
}

impl QueuedKernel {
    /// The function, once its module is loaded.
    pub(crate) fn function(&self) -> Option<&CudaFunction> {
        self.f.get()
    }

    /// Allows launches with up to `bytes` of dynamic shared memory: now when the function is
    /// loaded, else when it is.
    pub(crate) fn set_max_dynamic_shared(&self, bytes: u32) -> Result<(), GpuError> {
        let mut pending = lock(&self.max_dynamic_shared);
        match self.f.get() {
            Some(f) => set_max_dynamic_shared(f, bytes),
            None => {
                *pending = Some(bytes);
                Ok(())
            }
        }
    }
}

/// Allows launches of `f` with up to `bytes` of dynamic shared memory.
pub(crate) fn set_max_dynamic_shared(f: &CudaFunction, bytes: u32) -> Result<(), GpuError> {
    use cudarc::driver::sys::CUfunction_attribute_enum as A;
    Ok(f.set_attribute(
        A::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        bytes as i32,
    )?)
}

/// A module as [`KernelCache::request`] gives it: loaded, or queued by the thread's batch.
#[derive(Clone)]
pub(crate) enum Module {
    Loaded(Arc<CudaModule>),
    Queued(Arc<Queued>),
}

/// The modules and kernels a batch queued, in request order.
#[derive(Default)]
struct Batch {
    modules: Vec<Arc<Queued>>,
    by_key: HashMap<[u8; 32], Arc<Queued>>,
    kernels: Vec<Arc<QueuedKernel>>,
}

impl Batch {
    /// What was queued after the first `modules` modules and `kernels` kernels: a nested
    /// batch's own queue, taken out of the open batch.
    fn split_off(&mut self, modules: usize, kernels: usize) -> Batch {
        let tail = Batch {
            modules: self.modules.split_off(modules.min(self.modules.len())),
            by_key: HashMap::new(),
            kernels: self.kernels.split_off(kernels.min(self.kernels.len())),
        };
        for q in &tail.modules {
            self.by_key.remove(&q.key);
        }
        tail
    }
}

/// Ends the thread's deferring scope however [`KernelCache::deferring`]'s closure ends.
struct EndDeferring<'a>(&'a KernelCache, ThreadId);

impl Drop for EndDeferring<'_> {
    fn drop(&mut self) {
        lock(&self.0.deferring).remove(&self.1);
    }
}

/// Closes the thread's batch however [`KernelCache::batch`]'s closure ends (also by a panic).
struct CloseBatch<'a>(&'a KernelCache, ThreadId);

impl Drop for CloseBatch<'_> {
    fn drop(&mut self) {
        lock(&self.0.batches).remove(&self.1);
    }
}

/// NVRTC's version.
pub fn nvrtc_version() -> Result<(i32, i32), GpuError> {
    let (mut a, mut b) = (0, 0);
    // SAFETY: out pointers.
    unsafe { nvsys::nvrtcVersion(&mut a, &mut b) }
        .result()
        .map_err(super::nvrtc_error("nvrtcVersion"))?;
    Ok((a, b))
}

/// Architectures (XY of sm_XY) the loaded NVRTC can compile for.
pub fn supported_archs() -> Result<Vec<u32>, GpuError> {
    let mut n = 0;
    // SAFETY: out pointers sized from the first call.
    unsafe { nvsys::nvrtcGetNumSupportedArchs(&mut n) }
        .result()
        .map_err(super::nvrtc_error("nvrtcGetNumSupportedArchs"))?;
    let mut v = vec![0i32; n.max(0) as usize];
    unsafe { nvsys::nvrtcGetSupportedArchs(v.as_mut_ptr()) }
        .result()
        .map_err(super::nvrtc_error("nvrtcGetSupportedArchs"))?;
    Ok(v.into_iter().map(|a| a as u32).collect())
}

/// The default disk-cache directory (see the module docs); None when disabled or no home.
pub fn default_cache_dir() -> Option<PathBuf> {
    match std::env::var_os("LINUS_GPU_CACHE") {
        Some(v) if v == "off" || v.is_empty() => return None,
        Some(v) => return Some(PathBuf::from(v)),
        None => {}
    }
    if let Some(x) = std::env::var_os("XDG_CACHE_HOME").filter(|x| !x.is_empty()) {
        return Some(PathBuf::from(x).join("linus/gpu-kernels"));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/linus/gpu-kernels"))
}

fn create_private_dir(dir: &Path) -> Result<(), GpuError> {
    let err = |e: std::io::Error| GpuError::Cache {
        path: dir.to_path_buf(),
        msg: e.to_string(),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(err)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir).map_err(err)
    }
}

impl KernelCache {
    /// A cache for a device of compute capability `cc`, with the disk cache in `dir`.
    pub(crate) fn new(
        ctx: Arc<CudaContext>,
        cc: (i32, i32),
        dir: Option<PathBuf>,
    ) -> Result<Self, GpuError> {
        let nvrtc_version = nvrtc_version()?;
        let dev = (cc.0 * 10 + cc.1) as u32;
        let archs = supported_archs()?;
        let target = if archs.contains(&dev) {
            Target::Cubin(dev)
        } else {
            let best = archs
                .iter()
                .copied()
                .filter(|&a| a <= dev)
                .max()
                .ok_or_else(|| {
                    GpuError::NotCovered(format!(
                        "NVRTC {}.{} cannot compile for sm_{dev} or older",
                        nvrtc_version.0, nvrtc_version.1
                    ))
                })?;
            Target::Ptx(best)
        };
        let dump = std::env::var_os("LINUS_GPU_KERNEL_DUMP")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Ok(KernelCache {
            ctx,
            target,
            nvrtc_version,
            dir,
            dump,
            modules: Mutex::new(HashMap::new()),
            stats: Mutex::new(CacheStats::default()),
            batches: Mutex::new(HashMap::new()),
            compile_threads: AtomicUsize::new(usize::MAX),
            running: Mutex::new(0),
            slot_free: Condvar::new(),
            deferring: Mutex::new(HashSet::new()),
            deferred: Mutex::new(Deferred::default()),
        })
    }

    pub fn target(&self) -> &Target {
        &self.target
    }

    pub fn nvrtc_version(&self) -> (i32, i32) {
        self.nvrtc_version
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    pub fn stats(&self) -> CacheStats {
        lock(&self.stats).clone()
    }

    /// Drops the in-memory modules (the next request goes to disk), for tests.
    pub fn clear_memory(&self) {
        lock(&self.modules).clear();
    }

    /// The most modules the cache compiles at once from now on, all batches and threads together
    /// (at least 1; by default no limit beyond each batch's rayon pool): NVRTC's host memory
    /// grows with the compiles running at once, so the caller's memory plan sets it.
    pub fn set_compile_threads(&self, n: usize) {
        self.compile_threads.store(n.max(1), Ordering::Relaxed);
        self.slot_free.notify_all();
    }

    /// A compile slot: waits while [`KernelCache::set_compile_threads`] compiles run.
    fn compile_slot(&self) -> CompileSlot<'_> {
        let mut n = lock(&self.running);
        while *n >= self.compile_threads.load(Ordering::Relaxed).max(1) {
            n = self.slot_free.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
        let mut s = lock(&self.stats);
        s.peak_compiles = s.peak_compiles.max(*n);
        CompileSlot(self)
    }

    /// The device's architecture-specific target (`sm_XYa`): only where the cache compiles
    /// binaries for the device's own architecture (not PTX for an older one).
    pub fn arch_specific(&self) -> Result<Target, GpuError> {
        match self.target {
            Target::Cubin(a) => Ok(Target::CubinArchSpecific(a)),
            ref t => Err(GpuError::NotCovered(format!(
                "an architecture-specific kernel needs NVRTC to compile for the device's architecture \
                 (it compiles {})",
                t.tag()
            ))),
        }
    }

    fn options(&self, extra: &[&str], target: &Target) -> Vec<String> {
        let mut o: Vec<String> = BASE_OPTIONS.iter().map(|s| s.to_string()).collect();
        o.push(target.arch_option());
        o.extend(extra.iter().map(|s| s.to_string()));
        o
    }

    fn key(&self, src: &str, opts: &[String], target: &Target) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"linus-gpu kernel cache v1\n");
        h.update(
            format!(
                "nvrtc {}.{}\n{}\n",
                self.nvrtc_version.0,
                self.nvrtc_version.1,
                target.tag()
            )
            .as_bytes(),
        );
        for o in opts {
            h.update(o.as_bytes());
            h.update(b"\n");
        }
        h.update(b"\0");
        h.update(src.as_bytes());
        h.finalize().into()
    }

    fn path(&self, key: &[u8; 32], target: &Target) -> Option<PathBuf> {
        let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
        let ext = if target.is_cubin() { "cubin" } else { "ptx" };
        self.dir
            .as_ref()
            .map(|d| d.join(target.tag()).join(format!("{hex}.{ext}")))
    }

    fn load(&self, image: Vec<u8>, target: &Target) -> Result<Arc<CudaModule>, GpuError> {
        lock(&self.stats).loaded_bytes += image.len();
        let ptx = if target.is_cubin() {
            Ptx::from_binary(image)
        } else {
            // the driver takes the text as a C string: nvrtcGetPTX's terminating NUL (kept in
            // caches written before) would be an interior one
            let text = String::from_utf8_lossy(&image);
            Ptx::from_src(text.trim_end_matches('\0').to_string())
        };
        Ok(self.ctx.load_module(ptx)?)
    }

    /// The module compiled from `src` with the base options plus `extra`.
    pub fn module(
        &self,
        name: &str,
        src: &str,
        extra: &[&str],
    ) -> Result<Arc<CudaModule>, GpuError> {
        self.module_for(name, src, extra, &self.target.clone())
    }

    /// [`KernelCache::module`] for `target` (the device's own, or its architecture-specific
    /// one, [`KernelCache::arch_specific`]).
    pub fn module_for(
        &self,
        name: &str,
        src: &str,
        extra: &[&str],
        target: &Target,
    ) -> Result<Arc<CudaModule>, GpuError> {
        let opts = self.options(extra, target);
        let key = self.key(src, &opts, target);
        if let Some(m) = self.cached(name, src, &opts, target, &key) {
            return Ok(m);
        }
        // queued by a deferred batch: compiled once, here or there
        let deferred = lock(&self.deferred).by_key.get(&key).cloned();
        if let Some(q) = deferred {
            return self.load_queued(&q);
        }
        let job = self.job(name, src, opts, target, key);
        let image = self.compile_job(&job)?;
        self.load_compiled(&job, image)
    }

    /// The compile job of a module of key `key`: its source, options and file.
    fn job(&self, name: &str, src: &str, opts: Vec<String>, target: &Target, key: [u8; 32]) -> Job {
        Job {
            name: name.to_string(),
            src: src.to_string(),
            path: self.path(&key, target),
            opts,
            target: target.clone(),
            key,
        }
    }

    /// The module of key `key` from memory, else from disk (dumping its source when asked: the
    /// module docs).
    fn cached(
        &self,
        name: &str,
        src: &str,
        opts: &[String],
        target: &Target,
        key: &[u8; 32],
    ) -> Option<Arc<CudaModule>> {
        if let Some(m) = lock(&self.modules).get(key) {
            lock(&self.stats).memory_hits += 1;
            return Some(m.clone());
        }
        if let Some(d) = &self.dump {
            self.dump_source(d, key, name, src, opts, target);
        }
        let image = std::fs::read(self.path(key, target)?).ok()?;
        let m = self.load(image, target).ok()?;
        lock(&self.stats).disk_hits += 1;
        lock(&self.modules).insert(*key, m.clone());
        Some(m)
    }

    /// Compiles `job` in one of the cache's compile slots and keeps its image on disk.
    fn compile_job(&self, job: &Job) -> Result<Vec<u8>, GpuError> {
        let _slot = self.compile_slot();
        let t0 = Instant::now();
        let (image, _log) = compile(&job.name, &job.src, &job.opts, &job.target)?;
        {
            let mut s = lock(&self.stats);
            s.compiled += 1;
            s.compile_seconds += t0.elapsed().as_secs_f64();
        }
        if let Some(p) = &job.path {
            // a cache that cannot be written only costs a recompilation next time
            let _ = write_atomic(p, &image);
        }
        Ok(image)
    }

    /// Loads the image compiled for `job` and keeps the module in memory.
    fn load_compiled(&self, job: &Job, image: Vec<u8>) -> Result<Arc<CudaModule>, GpuError> {
        let m = self.load(image, &job.target)?;
        lock(&self.modules).insert(job.key, m.clone());
        Ok(m)
    }

    /// [`KernelCache::module_for`], except within a batch on this thread
    /// ([`KernelCache::batch`]), where a module in neither cache is queued (once per key).
    pub(crate) fn request(
        &self,
        name: &str,
        src: &str,
        extra: &[&str],
        target: &Target,
    ) -> Result<Module, GpuError> {
        let tid = std::thread::current().id();
        if !lock(&self.batches).contains_key(&tid) {
            return self
                .module_for(name, src, extra, target)
                .map(Module::Loaded);
        }
        let opts = self.options(extra, target);
        let key = self.key(src, &opts, target);
        if let Some(q) = lock(&self.batches)
            .get(&tid)
            .and_then(|b| b.by_key.get(&key).cloned())
        {
            return Ok(Module::Queued(q));
        }
        let deferred = lock(&self.deferred).by_key.get(&key).cloned();
        if let Some(q) = deferred {
            return Ok(Module::Queued(q));
        }
        if let Some(m) = self.cached(name, src, &opts, target, &key) {
            return Ok(Module::Loaded(m));
        }
        let q = Arc::new(Queued::new(self.job(name, src, opts, target, key)));
        if let Some(b) = lock(&self.batches).get_mut(&tid) {
            b.by_key.insert(q.key, q.clone());
            b.modules.push(q.clone());
        }
        Ok(Module::Queued(q))
    }

    /// The kernel `entry` of the queued module `q`, loaded when the thread's batch compiles it
    /// (or when it is first launched).
    pub(crate) fn queue_kernel(&self, q: Arc<Queued>, entry: &str) -> Arc<QueuedKernel> {
        let k = Arc::new(QueuedKernel {
            module: q,
            entry: entry.to_string(),
            f: OnceLock::new(),
            max_dynamic_shared: Mutex::new(None),
        });
        if let Some(b) = lock(&self.batches).get_mut(&std::thread::current().id()) {
            b.kernels.push(k.clone());
        }
        k
    }

    /// Runs `f` as a batch (module docs): the kernels it asks for on this thread that are in
    /// neither cache are queued, and when `f` returns Ok their modules compile together on the
    /// current rayon pool, the longest sources first (at most
    /// [`KernelCache::set_compile_threads`] compiles at once in the whole cache), and load; every
    /// kernel handed out is then loaded (a compile or load error is the batch's), unless the
    /// batch ends within [`KernelCache::deferring`]: then its queue waits for
    /// [`KernelCache::compile_deferred`]. When `f` fails, what it queued is dropped uncompiled. A batch within a
    /// batch open on this thread compiles its own queue when it ends, as one alone would.
    pub fn batch<T>(&self, f: impl FnOnce() -> Result<T, GpuError>) -> Result<T, GpuError> {
        let tid = std::thread::current().id();
        let mark = {
            let mut b = lock(&self.batches);
            match b.get(&tid) {
                Some(open) => Some((open.modules.len(), open.kernels.len())),
                None => {
                    b.insert(tid, Batch::default());
                    None
                }
            }
        };
        if let Some((modules, kernels)) = mark {
            let out = f();
            let own = lock(&self.batches)
                .get_mut(&tid)
                .map(|open| open.split_off(modules, kernels))
                .unwrap_or_default();
            let out = out?;
            self.finish(tid, own)?;
            return Ok(out);
        }
        let close = CloseBatch(self, tid);
        let out = f();
        let batch = lock(&self.batches).remove(&tid).unwrap_or_default();
        drop(close);
        let out = out?;
        self.finish(tid, batch)?;
        Ok(out)
    }

    /// A batch's queue at its end: compiled, or within a deferring scope left for
    /// [`KernelCache::compile_deferred`].
    fn finish(&self, tid: ThreadId, batch: Batch) -> Result<(), GpuError> {
        if !lock(&self.deferring).contains(&tid) {
            return self.flush(batch).map(|_| ());
        }
        let mut d = lock(&self.deferred);
        for q in batch.modules {
            if let std::collections::hash_map::Entry::Vacant(e) = d.by_key.entry(q.key) {
                e.insert(q.clone());
                d.modules.push(q);
            }
        }
        d.kernels.extend(batch.kernels.iter().map(Arc::downgrade));
        Ok(())
    }

    /// Runs `f` with the batches ending on this thread deferred (module docs): their queue waits
    /// for [`KernelCache::compile_deferred`]. Within a deferring scope, `f` runs in it.
    pub fn deferring<T>(&self, f: impl FnOnce() -> T) -> T {
        let tid = std::thread::current().id();
        let opened = lock(&self.deferring).insert(tid);
        let _end = opened.then(|| EndDeferring(self, tid));
        f()
    }

    /// Compiles the deferred batches' queue as one batch on the current rayon pool (the modules
    /// of the kernels still alive) and loads their kernels; the number of modules it compiled.
    pub fn compile_deferred(&self) -> Result<usize, GpuError> {
        let d = std::mem::take(&mut *lock(&self.deferred));
        let kernels: Vec<Arc<QueuedKernel>> = d.kernels.iter().filter_map(Weak::upgrade).collect();
        let live: HashSet<[u8; 32]> = kernels.iter().map(|k| k.module.key).collect();
        let modules = d
            .modules
            .into_iter()
            .filter(|q| live.contains(&q.key))
            .collect();
        self.flush(Batch {
            modules,
            by_key: HashMap::new(),
            kernels,
        })
    }

    /// Compiles a batch's queued modules (those not compiled yet), loads them and its kernels;
    /// the number of modules it compiled. Its workers are the current pool's (at most one task
    /// per module); the compiles at once are the cache's slots' ([`KernelCache::compile_slot`]).
    fn flush(&self, batch: Batch) -> Result<usize, GpuError> {
        let mut todo: Vec<&Queued> = batch
            .modules
            .iter()
            .filter(|q| q.module.get().is_none())
            .map(|q| &**q)
            .collect();
        // the longest sources first (the compile time grows with them), so that the longest
        // compiles do not start last
        todo.sort_by_key(|q| std::cmp::Reverse(q.src_len));
        let workers = self
            .compile_threads
            .load(Ordering::Relaxed)
            .min(rayon::current_num_threads())
            .min(todo.len());
        let next = AtomicUsize::new(0);
        let work = || {
            while let Some(q) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                self.compile_queued(q);
            }
        };
        if workers > 1 {
            rayon::scope(|s| {
                for _ in 0..workers {
                    s.spawn(|_| work());
                }
            });
        } else {
            work();
        }
        for q in &batch.modules {
            self.load_queued(q)?;
        }
        for k in &batch.kernels {
            self.resolve(k)?;
        }
        Ok(todo.len())
    }

    /// Compiles `q` unless it is compiled or loaded already (under its image's lock: once).
    fn compile_queued(&self, q: &Queued) {
        let mut image = lock(&q.image);
        if image.is_none() && q.module.get().is_none() {
            if let Some(job) = &*lock(&q.job) {
                *image = Some(self.compile_job(job));
            }
        }
    }

    /// The module of `q`: loaded once, from its image (compiled here when no batch compiled it
    /// yet), under its image's lock; its compile job (the source) goes then.
    fn load_queued(&self, q: &Queued) -> Result<Arc<CudaModule>, GpuError> {
        if let Some(m) = q.module.get() {
            return Ok(m.clone());
        }
        let mut image = lock(&q.image);
        if let Some(m) = q.module.get() {
            return Ok(m.clone());
        }
        let compiled = match image.take() {
            Some(r) => r?,
            None => match &*lock(&q.job) {
                Some(job) => self.compile_job(job)?,
                None => {
                    return Err(GpuError::Contract(format!(
                        "module {}: neither loaded nor compilable",
                        q.name
                    )))
                }
            },
        };
        let m = self.load(compiled, &q.target)?;
        lock(&self.modules).insert(q.key, m.clone());
        let m = q.module.get_or_init(|| m).clone();
        drop(image);
        *lock(&q.job) = None;
        Ok(m)
    }

    /// The function of the queued kernel `k`, loading its module first if no batch did (a
    /// launch within the batch that queued it), with the dynamic shared memory it was allowed.
    pub(crate) fn resolve<'k>(&self, k: &'k QueuedKernel) -> Result<&'k CudaFunction, GpuError> {
        if let Some(f) = k.f.get() {
            return Ok(f);
        }
        let deferred = lock(&self.deferred)
            .by_key
            .get(&k.module.key)
            .is_some_and(|q| Arc::ptr_eq(q, &k.module));
        if deferred {
            // the deferred queue at once, this kernel's module among it
            self.compile_deferred()?;
            if let Some(f) = k.f.get() {
                return Ok(f);
            }
        }
        let m = self.load_queued(&k.module)?;
        let pending = lock(&k.max_dynamic_shared);
        if k.f.get().is_none() {
            let f = m.load_function(&k.entry)?;
            if let Some(bytes) = *pending {
                set_max_dynamic_shared(&f, bytes)?;
            }
            let _ = k.f.set(f);
        }
        drop(pending);
        k.f.get().ok_or_else(|| {
            GpuError::Contract(format!(
                "kernel {} of {}: not loaded",
                k.entry, k.module.name
            ))
        })
    }

    /// `$LINUS_GPU_KERNEL_DUMP`: the module's source and its description in `dir` (module
    /// docs). Best effort: a dump that cannot be written changes nothing else.
    fn dump_source(
        &self,
        dir: &Path,
        key: &[u8; 32],
        name: &str,
        src: &str,
        opts: &[String],
        target: &Target,
    ) {
        let hex = |b: &[u8]| -> String { b.iter().map(|x| format!("{x:02x}")).collect() };
        let quote = |s: &str| -> String {
            let mut q = String::from("\"");
            for c in s.chars() {
                match c {
                    '"' => q.push_str("\\\""),
                    '\\' => q.push_str("\\\\"),
                    c if (c as u32) < 0x20 => q.push_str(&format!("\\u{:04x}", c as u32)),
                    c => q.push(c),
                }
            }
            q.push('"');
            q
        };
        let options: Vec<String> = opts.iter().map(|o| quote(o)).collect();
        let meta = format!(
            "{{\"name\": {}, \"options\": [{}], \"target\": {}, \"nvrtc\": \"{}.{}\", \"source_sha256\": \"{}\"}}\n",
            quote(name),
            options.join(", "),
            quote(&target.tag()),
            self.nvrtc_version.0,
            self.nvrtc_version.1,
            hex(&Sha256::digest(src.as_bytes()))
        );
        let key = hex(key);
        let _ = write_atomic(&dir.join(format!("{key}.cu")), src.as_bytes());
        let _ = write_atomic(&dir.join(format!("{key}.json")), meta.as_bytes());
    }

    /// Compiles `src` without caching and returns NVRTC's log (with `extra` options such as
    /// `--ptxas-options=-v`, which reports registers, spills and shared memory per kernel).
    pub fn compile_log(&self, name: &str, src: &str, extra: &[&str]) -> Result<String, GpuError> {
        Ok(compile(name, src, &self.options(extra, &self.target), &self.target)?.1)
    }
}

/// A temporary name beside `path` that no other writer uses: the process id alone repeats
/// across containers that share a cache volume (each has its own pid namespace), so the name
/// also carries 64 random bits (std's per-thread random hash keys, seeded by the OS, mixed with
/// the clock and a per-process counter).
fn temp_name(path: &Path) -> PathBuf {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    h.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    path.with_file_name(format!(
        ".{}.{}.{:016x}.tmp",
        path.file_name().unwrap().to_string_lossy(),
        std::process::id(),
        h.finish()
    ))
}

/// Writes `data` to a unique temporary file beside `path` and renames it over `path` (atomic
/// on one file system): concurrent writers, also in other containers on a shared cache
/// volume, never see a partial file, and the last rename wins with a complete one.
fn write_atomic(path: &Path, data: &[u8]) -> Result<(), GpuError> {
    let dir = path.parent().expect("cache file has a parent");
    create_private_dir(dir)?;
    let tmp = temp_name(path);
    let err = |e: std::io::Error| GpuError::Cache {
        path: path.to_path_buf(),
        msg: e.to_string(),
    };
    let r = std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r.map_err(err)
}

fn log_of(prog: nvsys::nvrtcProgram) -> String {
    // SAFETY: prog is a live program.
    match unsafe { nv::get_program_log(prog) } {
        Ok(v) => {
            let bytes: Vec<u8> = v
                .into_iter()
                .map(|c| c as u8)
                .take_while(|&c| c != 0)
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }
        Err(e) => format!("(no log: {e:?})"),
    }
}

/// Compiles the full source `src` ([`super::device::kernel_source`]) for `target` with the
/// cache's options ([`BASE_OPTIONS`] and the architecture), without a context and without the
/// cache: the image and the compiler log. For the compile test of every module (no device).
pub fn compile_uncached(
    name: &str,
    src: &str,
    target: &Target,
) -> Result<(Vec<u8>, String), GpuError> {
    let mut opts: Vec<String> = BASE_OPTIONS.iter().map(|s| s.to_string()).collect();
    opts.push(target.arch_option());
    compile(name, src, &opts, target)
}

/// Compiles `src`; returns the CUBIN or PTX image and the compiler log.
fn compile(
    name: &str,
    src: &str,
    opts: &[String],
    target: &Target,
) -> Result<(Vec<u8>, String), GpuError> {
    let csrc = CString::new(src)
        .map_err(|_| GpuError::Contract(format!("kernel source {name} contains a NUL byte")))?;
    let cname = CString::new(format!("{name}.cu")).unwrap();
    let prog = nv::create_program(&csrc, Some(&cname))
        .map_err(super::nvrtc_error("nvrtcCreateProgram"))?;
    // SAFETY: prog is live until destroy_program below.
    let res = unsafe { nv::compile_program(prog, opts) };
    let log = log_of(prog);
    let out = match res {
        Err(_) => Err(GpuError::Compile {
            name: name.to_string(),
            log: log.clone(),
        }),
        Ok(()) => match target {
            Target::Cubin(_) | Target::CubinArchSpecific(_) => {
                let mut n = 0usize;
                // SAFETY: sized buffer for the CUBIN of a compiled program.
                unsafe { nvsys::nvrtcGetCUBINSize(prog, &mut n) }
                    .result()
                    .map_err(super::nvrtc_error("nvrtcGetCUBINSize"))?;
                let mut v = vec![0u8; n];
                unsafe { nvsys::nvrtcGetCUBIN(prog, v.as_mut_ptr() as *mut _) }
                    .result()
                    .map_err(super::nvrtc_error("nvrtcGetCUBIN"))?;
                Ok(v)
            }
            Target::Ptx(_) => {
                // SAFETY: compiled program.
                let v = unsafe { nv::get_ptx(prog) }.map_err(super::nvrtc_error("nvrtcGetPTX"))?;
                // the text without nvrtcGetPTX's terminating NUL
                Ok(v.into_iter()
                    .map(|c| c as u8)
                    .take_while(|&c| c != 0)
                    .collect())
            }
        },
    };
    // SAFETY: created above, destroyed once.
    let _ = unsafe { nv::destroy_program(prog) };
    out.map(|img| (img, log))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_names_are_unique_and_beside_the_file() {
        let p = Path::new("/cache/sm_120/abc.cubin");
        let names: std::collections::HashSet<PathBuf> = (0..1000).map(|_| temp_name(p)).collect();
        assert_eq!(names.len(), 1000);
        for t in &names {
            assert_eq!(t.parent(), p.parent());
            let f = t.file_name().unwrap().to_string_lossy();
            assert!(f.starts_with(".abc.cubin.") && f.ends_with(".tmp"), "{f}");
        }
    }

    #[test]
    fn concurrent_atomic_writes_leave_one_complete_file() {
        let dir = std::env::temp_dir().join(format!("linus-gpu-nvrtc-test-{}", std::process::id()));
        let path = dir.join("k.cubin");
        let contents: Vec<Vec<u8>> = (0..8u8).map(|i| vec![i; 1 << 16]).collect();
        std::thread::scope(|s| {
            for c in &contents {
                let path = &path;
                s.spawn(move || {
                    for _ in 0..20 {
                        write_atomic(path, c).unwrap();
                    }
                });
            }
        });
        let got = std::fs::read(&path).unwrap();
        assert!(contents.contains(&got));
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left.len(), 1, "temporary files left: {left:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
