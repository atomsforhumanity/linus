//! Kernels against linus's CPU implementations, the kernel cache, and run-to-run determinism.
#![cfg(feature = "gpu")]

mod common;

use linus_gpu::cpu::{eval_ao, ncomp, GridSpec};
use linus_gpu::harness::{self, compare};
use linus_gpu::kernels::colloc::GpuCollocator;
use linus_gpu::kernels::eri3c::{Class, ClassWork, GpuEri3c, Variant};
use linus_gpu::Gpu;

#[test]
fn kernel_cache_compiles_once_and_reloads_from_disk() {
    let Some(_g) = common::gpu() else { return };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("linus-gpu-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = "extern \"C\" __global__ void k(double *x) { x[threadIdx.x] *= 2.0; }";
    let gpu = Gpu::open(0, Some(dir.clone()), None).unwrap();
    gpu.kernel("t", src, "k").unwrap();
    gpu.kernel("t", src, "k").unwrap();
    let s = gpu.kernel_cache().stats();
    assert_eq!((s.compiled, s.memory_hits, s.disk_hits), (1, 1, 0));
    gpu.kernel_cache().clear_memory();
    gpu.kernel("t", src, "k").unwrap();
    assert_eq!(gpu.kernel_cache().stats().disk_hits, 1);
    // a new process-level cache finds the file; a changed source does not
    let gpu2 = Gpu::open(0, Some(dir.clone()), None).unwrap();
    gpu2.kernel("t", src, "k").unwrap();
    gpu2.kernel("t", &format!("{src}\n// changed"), "k")
        .unwrap();
    let s2 = gpu2.kernel_cache().stats();
    assert_eq!((s2.disk_hits, s2.compiled), (1, 1));
    let files = std::fs::read_dir(dir.join(gpu.info().arch()))
        .map(|d| d.count())
        .unwrap_or(0);
    assert_eq!(files, 2, "one cached image per distinct source");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A module of its own per `i`: kernel `k` adds `i` to x[thread] times a dynamic shared slot.
fn numbered_source(i: usize) -> String {
    format!(
        "extern \"C\" __global__ void k(double *x) {{ extern __shared__ double s[]; \
         s[threadIdx.x] = {i}.0; __syncthreads(); x[threadIdx.x] = 2.0 * x[threadIdx.x] + s[threadIdx.x]; }}"
    )
}

/// The cached images in `dir` for the device's target, by file name.
fn images(gpu: &Gpu, dir: &std::path::Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir.join(gpu.info().arch()))
        .map(|d| {
            d.map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect()
        })
        .unwrap_or_default()
}

/// A batch compiles its queued modules several at a time into the images one compile at a time
/// makes (the same keys, the same bytes); its kernels are loaded when it returns, with the
/// dynamic shared memory allowed while queued, and launch.
#[test]
fn a_batch_compiles_the_same_images_and_loads_its_kernels() {
    let Some(_g) = common::gpu() else { return };
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (d1, d2) = (
        tmp.join(format!("linus-gpu-batch-serial-{}", std::process::id())),
        tmp.join(format!("linus-gpu-batch-parallel-{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&d1);
    let _ = std::fs::remove_dir_all(&d2);
    let n = 6;
    let serial = Gpu::open(0, Some(d1.clone()), None).unwrap();
    for i in 0..n {
        serial.kernel("t", &numbered_source(i), "k").unwrap();
    }
    let gpu = Gpu::open(0, Some(d2.clone()), None).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let kernels = pool
        .install(|| {
            gpu.compile_batch(|| {
                let mut ks = Vec::new();
                for i in 0..n {
                    let k = gpu.kernel("t", &numbered_source(i), "k")?;
                    // queued: no function yet, the attribute kept for the load
                    assert!(k.registers().is_none());
                    k.set_max_dynamic_shared(64 * 1024)?;
                    ks.push(k);
                }
                // the same module twice in a batch: one compile
                ks.push(gpu.kernel("t", &numbered_source(0), "k")?);
                Ok(ks)
            })
        })
        .unwrap();
    let s = gpu.kernel_cache().stats();
    assert_eq!((s.compiled, s.memory_hits, s.disk_hits), (n, 0, 0));
    assert_eq!(images(&serial, &d1), images(&gpu, &d2));
    assert_eq!(images(&gpu, &d2).len(), n);
    for (i, k) in kernels.iter().enumerate() {
        assert!(k.registers().is_some(), "kernel {i} not loaded");
        let x = gpu.upload(&[1.0f64; 32]).unwrap();
        let cfg = linus_gpu::Launch {
            grid: (1, 1, 1),
            block: (32, 1, 1),
            shared_bytes: 56 * 1024,
        };
        // SAFETY: k(double *x) over 32 threads, 32 doubles; 56 KiB of dynamic shared memory
        // (above the default 48 KiB: the batch applied the opt-in).
        unsafe { gpu.launch(k, cfg, &[linus_gpu::Arg::buf(&x)]) }.unwrap();
        let want = 2.0 + (i % n) as f64;
        assert!(gpu.download(&x).unwrap().iter().all(|&v| v == want));
    }
    let _ = std::fs::remove_dir_all(&d1);
    let _ = std::fs::remove_dir_all(&d2);
}

/// Within its batch a queued kernel launches (its module compiles on the spot, the rest when
/// the batch ends); a batch within a batch compiles its own queue when it ends; a batch whose
/// closure fails compiles nothing it queued; a compile error is the batch's.
#[test]
fn batches_launch_early_fail_whole_and_nest() {
    let Some(_g) = common::gpu() else { return };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("linus-gpu-nest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let gpu = Gpu::open(0, Some(dir.clone()), None).unwrap();
    let tag = format!("// batch test {}", std::process::id());
    let src = |i: usize| format!("{}\n{tag}", numbered_source(100 + i));
    let before = gpu.kernel_cache().stats().compiled;
    let x = gpu.upload(&[1.0f64; 32]).unwrap();
    let cfg = linus_gpu::Launch {
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_bytes: 32 * 8,
    };
    gpu.compile_batch(|| {
        let a = gpu.kernel("t", &src(0), "k")?;
        let b = gpu.kernel("t", &src(1), "k")?;
        // SAFETY: k(double *x) over 32 threads and 32 doubles.
        unsafe { gpu.launch(&a, cfg, &[linus_gpu::Arg::buf(&x)]) }?;
        assert!(a.registers().is_some());
        assert_eq!(gpu.kernel_cache().stats().compiled, before + 1);
        // nested: its own kernel loaded when it ends, the outer batch's still queued
        let c = gpu.compile_batch(|| gpu.kernel("t", &src(2), "k"))?;
        assert!(c.registers().is_some());
        assert!(b.registers().is_none());
        assert_eq!(gpu.kernel_cache().stats().compiled, before + 2);
        Ok(())
    })
    .unwrap();
    assert_eq!(gpu.kernel_cache().stats().compiled, before + 3);
    assert_eq!(gpu.download(&x).unwrap()[0], 102.0);
    let r: Result<(), _> = gpu.compile_batch(|| {
        gpu.kernel("t", &src(3), "k")?;
        Err(linus_gpu::error::GpuError::Contract("stop".into()))
    });
    assert!(r.is_err());
    assert_eq!(gpu.kernel_cache().stats().compiled, before + 3);
    let err = gpu
        .compile_batch(|| {
            gpu.kernel("t", &src(4), "k")?;
            gpu.kernel(
                "bad",
                "extern \"C\" __global__ void k() { undeclared(); }",
                "k",
            )
        })
        .unwrap_err();
    assert!(err.to_string().contains("undeclared"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// However many batches run at once, the cache compiles at most `set_compile_threads` modules at
/// a time (every compile takes a slot): two threads' batches of four modules each, each batch
/// with workers to spare, peak at the limit of 2.
#[test]
fn the_compile_limit_holds_across_batches() {
    let Some(_g) = common::gpu() else { return };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("linus-gpu-limit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let gpu = Gpu::open(0, Some(dir.clone()), None).unwrap();
    gpu.set_compile_threads(2);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    std::thread::scope(|s| {
        for t in 0..2 {
            let (gpu, pool) = (&gpu, &pool);
            s.spawn(move || {
                pool.install(|| {
                    gpu.compile_batch(|| {
                        (0..4)
                            .map(|i| gpu.kernel("t", &numbered_source(300 + 10 * t + i), "k"))
                            .collect::<Result<Vec<_>, _>>()
                    })
                })
                .unwrap()
            });
        }
    });
    let st = gpu.kernel_cache().stats();
    assert_eq!(st.compiled, 8);
    assert_eq!(st.peak_compiles, 2, "{st:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// PTX for an older architecture (what the cache compiles where NVRTC does not know the
/// device's), JIT-compiled by the driver: it loads, also again from the disk cache (the text
/// without nvrtcGetPTX's terminating NUL).
#[test]
fn a_ptx_module_loads_and_reloads() {
    let Some(_g) = common::gpu() else { return };
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("linus-gpu-ptx-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let gpu = Gpu::open(0, Some(dir.clone()), None).unwrap();
    let cache = gpu.kernel_cache();
    let src = gpu.kernel_source(&numbered_source(400));
    let target = linus_gpu::nvrtc::Target::Ptx(80);
    let m = cache.module_for("t", &src, &[], &target).unwrap();
    assert!(m.load_function("k").is_ok());
    cache.clear_memory();
    let m = cache.module_for("t", &src, &[], &target).unwrap();
    assert!(m.load_function("k").is_ok());
    let st = cache.stats();
    assert_eq!((st.compiled, st.disk_hits), (1, 1), "{st:?}");
    let ptx: Vec<_> = std::fs::read_dir(dir.join("compute_80"))
        .unwrap()
        .map(|e| std::fs::read(e.unwrap().path()).unwrap())
        .collect();
    assert_eq!(ptx.len(), 1);
    assert!(!ptx[0].contains(&0), "a NUL in the cached PTX");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A batch ending in a deferring scope compiles nothing: its queue compiles in `compile_deferred`
/// (on the caller's pool, from any thread) into the images one compile at a time makes, and its
/// kernels load then; a dropped kernel's module compiles nothing; a deferred kernel launched
/// before compiles the whole deferred queue on the spot.
#[test]
fn deferred_batches_compile_later_into_the_same_images() {
    let Some(_g) = common::gpu() else { return };
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (d1, d2) = (
        tmp.join(format!("linus-gpu-defer-serial-{}", std::process::id())),
        tmp.join(format!("linus-gpu-defer-{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&d1);
    let _ = std::fs::remove_dir_all(&d2);
    let src = |i: usize| numbered_source(200 + i);
    let serial = Gpu::open(0, Some(d1.clone()), None).unwrap();
    for i in 0..4 {
        serial.kernel("t", &src(i), "k").unwrap();
    }
    let gpu = Gpu::open(0, Some(d2.clone()), None).unwrap();
    // a setup on a thread of its own, its batches deferred; the dropped kernel's module is 4
    let kept = std::thread::scope(|s| {
        s.spawn(|| {
            gpu.deferring_compiles(|| {
                let ks = gpu
                    .compile_batch(|| (0..4).map(|i| gpu.kernel("t", &src(i), "k")).collect())
                    .unwrap();
                let dropped = gpu.compile_batch(|| gpu.kernel("t", &src(4), "k")).unwrap();
                drop(dropped);
                ks
            })
        })
        .join()
        .unwrap()
    });
    let kept: Vec<linus_gpu::Kernel> = kept;
    assert_eq!(gpu.kernel_cache().stats().compiled, 0);
    assert!(kept.iter().all(|k| k.registers().is_none()));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    assert_eq!(pool.install(|| gpu.compile_deferred()).unwrap(), 4);
    assert_eq!(gpu.kernel_cache().stats().compiled, 4);
    assert!(kept.iter().all(|k| k.registers().is_some()));
    assert_eq!(images(&serial, &d1), images(&gpu, &d2));
    // a deferred kernel launched before the deferred compile compiles the queue then
    let ks: Vec<linus_gpu::Kernel> = gpu.deferring_compiles(|| {
        gpu.compile_batch(|| (5..7).map(|i| gpu.kernel("t", &src(i), "k")).collect())
            .unwrap()
    });
    let x = gpu.upload(&[1.0f64; 32]).unwrap();
    let cfg = linus_gpu::Launch {
        grid: (1, 1, 1),
        block: (32, 1, 1),
        shared_bytes: 32 * 8,
    };
    // SAFETY: k(double *x) over 32 threads and 32 doubles.
    unsafe { gpu.launch(&ks[0], cfg, &[linus_gpu::Arg::buf(&x)]) }.unwrap();
    assert_eq!(gpu.download(&x).unwrap()[0], 207.0);
    assert!(ks[1].registers().is_some());
    assert_eq!(gpu.kernel_cache().stats().compiled, 6);
    assert_eq!(gpu.compile_deferred().unwrap(), 0);
    assert_eq!(gpu.kernel_cache().stats().compiled, 6);
    let _ = std::fs::remove_dir_all(&d1);
    let _ = std::fs::remove_dir_all(&d2);
}

#[test]
fn compile_errors_carry_the_log() {
    let Some(gpu) = common::gpu() else { return };
    let err = gpu
        .kernel(
            "bad",
            "extern \"C\" __global__ void k() { undeclared(); }",
            "k",
        )
        .unwrap_err();
    assert!(err.to_string().contains("undeclared"), "{err}");
}

#[test]
fn collocation_matches_eval_ao_on_u1an39_tzvp() {
    let Some(gpu) = common::gpu() else { return };
    // every 50th point of the grid: all atoms and radial shells are represented
    check_collocation(
        &gpu,
        &harness::structure("u1an39").unwrap(),
        "def2-tzvp",
        50,
    );
}

#[test]
fn collocation_matches_eval_ao_with_g_shells() {
    let Some(gpu) = common::gpu() else { return };
    let mol = small_molecule();
    assert_eq!(harness::basis(&mol, "def2-qzvp").unwrap().max_l(), 4);
    check_collocation(&gpu, &mol, "def2-qzvp", 20);
}

/// GPU collocation (value and gradient) of `basis_name` on every `step`-th point of the PySCF
/// level-3 grid against linus-ints' `eval_ao`.
fn check_collocation(gpu: &Gpu, mol: &harness::Structure, basis_name: &str, step: usize) {
    let basis = harness::basis(mol, basis_name).unwrap();
    let grid = harness::grid(mol, &GridSpec::pyscf(3)).unwrap();
    let pick: Vec<usize> = (0..grid.len()).step_by(step).collect();
    let np = pick.len();
    let (x, y, z): (Vec<f64>, Vec<f64>, Vec<f64>) = (
        pick.iter().map(|&i| grid.x[i]).collect(),
        pick.iter().map(|&i| grid.y[i]).collect(),
        pick.iter().map(|&i| grid.z[i]).collect(),
    );
    let nao = basis.nbf;
    let order = 1;
    let nc = ncomp(order);
    let mut cpu = vec![0.0; nc * nao * np];
    let shells: Vec<usize> = (0..basis.shells.len()).collect();
    eval_ao(&basis, &shells, &x, &y, &z, order, &mut cpu);

    let col = GpuCollocator::new(gpu, &basis, order).unwrap();
    let (dx, dy, dz) = (
        gpu.upload(&x).unwrap(),
        gpu.upload(&y).unwrap(),
        gpu.upload(&z).unwrap(),
    );
    let mut out = gpu.alloc_zeros::<f64>(nc * nao * np).unwrap();
    col.eval(gpu, &dx, &dy, &dz, np, np, &mut out).unwrap();
    let g1 = gpu.download(&out).unwrap();
    col.eval(gpu, &dx, &dy, &dz, np, np, &mut out).unwrap();
    let g2 = gpu.download(&out).unwrap();
    assert!(
        g1.iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()),
        "collocation not deterministic"
    );

    // per component: relative to the largest value of that component
    for d in 0..nc {
        let r = d * nao * np..(d + 1) * nao * np;
        let st = compare(&g1[r.clone()], &cpu[r]);
        eprintln!("{basis_name} (lmax {}) component {d}: {st}", basis.max_l());
        st.check(0.0, 2e-14).unwrap();
    }
}

fn small_molecule() -> harness::Structure {
    // the first 14 atoms of u1an39 (C, F, N, O, H): enough d shells for every code path
    let mut m = harness::structure("u1an39").unwrap();
    m.z.truncate(14);
    m.positions.truncate(14);
    m
}

#[test]
fn eri3c_dd_d_matches_pair_block() {
    let Some(gpu) = common::gpu() else { return };
    let mol = small_molecule();
    let basis = harness::basis(&mol, "def2-tzvp").unwrap();
    let aux = harness::basis(&mol, "def2-universal-jkfit").unwrap();
    for class in [
        Class {
            la: 2,
            lb: 2,
            lk: 2,
        },
        Class {
            la: 2,
            lb: 1,
            lk: 3,
        },
        Class {
            la: 1,
            lb: 0,
            lk: 0,
        },
    ] {
        let work = ClassWork::new(&basis, &aux, class);
        assert!(
            !work.pairs.is_empty() && !work.aux.shells.is_empty(),
            "{}",
            class.tag()
        );
        let cpu = work.cpu();
        for v in [Variant::H, Variant::G] {
            let k = GpuEri3c::new(&gpu, &work, v).unwrap();
            let mut out = gpu.alloc_zeros::<f64>(k.out_len()).unwrap();
            k.run(&gpu, &mut out).unwrap();
            let g1 = gpu.download(&out).unwrap();
            k.run(&gpu, &mut out).unwrap();
            let g2 = gpu.download(&out).unwrap();
            assert!(
                g1.iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} {v:?}: not deterministic",
                class.tag()
            );
            let st = compare(&g1, &cpu);
            eprintln!(
                "{} {v:?}: {} pairs, {} aux shells: {st}",
                class.tag(),
                work.pairs.len(),
                work.aux.shells.len()
            );
            st.check(0.0, 1e-13).unwrap();
        }
    }
}
