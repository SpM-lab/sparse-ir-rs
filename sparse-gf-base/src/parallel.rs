//! Explicit parallel execution on a caller-supplied [`threadteam::Exec`].
//!
//! All parallel regions of this crate (the SVE blocks, the ACA steps, the
//! double-double products, the Matsubara evaluations of `sparse-gf-ir-basis`, and
//! the multi-task ESPRIT/contour-integral stages of `sparse-gf-minipole`) go
//! through the functions here with an explicit [`Exec`] token. The default
//! public entry points pass [`Exec::serial`], which runs everything inline on
//! the calling thread and never starts any thread pool. (Single-matrix SVDs and
//! eigendecompositions in `sparse-gf-ir-core` / `sparse-gf-minipole` run through
//! tenferro 0.13's `CpuEngine::serial()` by default — or a caller-supplied
//! `tenferro_tensor::Engine` via the `*_with_engine` variants — and never build
//! a thread pool of their own; see #344.)
//!
//! Only plain [`Exec`] operations (`fork`) are used: `Exec::team` and `Team`
//! are never called, so the library performs no CPU pinning or worker
//! reservation. A caller passing a team-derived `Exec` is accepted as it is.
//!
//! Every job handed out here runs under the FPU state of the thread that
//! hands it out (`crate::fpu_check::FpuContext`), so the threaded paths
//! compute exactly what the serial ones would. They are used only where each
//! value is computed by the same operations whatever the threading, so the
//! results do not depend on the number of threads.
//!
//! Each parallel region states its estimated work in `f64` operations and
//! runs on the calling thread below the one threshold [`PARALLEL_MIN_WORK`]
//! (or when [`Exec::is_serial`] is true).
//!
//! Internal to the sparse-gf crates; not part of the public API.

use threadteam::Exec;

/// Parallel regions with less work than this, in `f64` operations, run on the
/// calling thread (dispatching to the pool would cost more than it saves).
/// On an M1 Pro, `compute_sve` was fastest at about this threshold both in
/// `f64` (ε ≥ 10⁻⁸) and, counting a double-double operation as 16 `f64`
/// ones, in double-double.
pub const PARALLEL_MIN_WORK: usize = 1 << 19;

/// [`for_each_chunk`] splits its work into this many chunks per thread, so
/// that idle threads take over the chunks of slower ones (on a CPU with
/// performance and efficiency cores, the latter would otherwise hold up the
/// whole region). On an M1 Pro, this made the double-double `compute_sve`
/// 10–15 % faster on 8 threads than one chunk per thread.
const CHUNKS_PER_THREAD: usize = 4;

/// Wrapper for sharing a raw base pointer across tasks that access strictly
/// disjoint offsets of an exclusively borrowed slice.
struct SendMutPtr<T>(*mut T);

// SAFETY: only used to hand pairwise-disjoint elements or sub-slices of an
// exclusively borrowed slice to tasks launched by `Exec::fork`, which joins
// before the borrow ends. `T: Send` makes writing those elements from worker
// threads sound.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    /// # Safety
    /// Caller must ensure `offset` is within the allocated object of `self.0`.
    #[inline]
    unsafe fn add(&self, offset: usize) -> *mut T {
        // SAFETY: forwarded to caller's precondition.
        unsafe { self.0.add(offset) }
    }
}

/// Run `f(start, chunk)` over contiguous chunks of `out`, where `start` is the
/// index of `chunk[0]` in `out`; using `exec` when `work` (in `f64`
/// operations) is at least [`PARALLEL_MIN_WORK`] and `exec` is not serial.
/// Each element must depend only on its own index, so the result does not
/// depend on the chunking.
pub fn for_each_chunk<T: Send>(
    exec: Exec<'_>,
    out: &mut [T],
    work: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if out.len() <= 1 || exec.is_serial() || work < PARALLEL_MIN_WORK {
        f(0, out);
        return;
    }
    let n_threads = exec.budget().get();
    let chunk_len = out
        .len()
        .div_ceil(n_threads.min(out.len()) * CHUNKS_PER_THREAD);
    let n_chunks = out.len().div_ceil(chunk_len);
    let total_len = out.len();
    let base = SendMutPtr(out.as_mut_ptr());
    let fpu = crate::fpu_check::FpuContext::current();
    let f = &f;
    exec.fork(n_chunks, |c, _child| {
        let start = c * chunk_len;
        let len = chunk_len.min(total_len - start);
        // SAFETY: `exec.fork(n_chunks, ..)` runs each `c in 0..n_chunks`
        // exactly once, so the slices `start..start + len` are pairwise
        // disjoint and contained in `0..total_len`. `out` stays exclusively
        // borrowed for the entire `exec.fork` call, which joins before
        // returning or unwinding.
        let chunk = unsafe { std::slice::from_raw_parts_mut(base.add(start), len) };
        fpu.run(|| f(start, chunk));
    });
}

/// `[f(0, child_0), ..., f(n - 1, child_{n-1})]`, splitting `exec`'s budget
/// across the items with [`Exec::fork`] when `work` (in `f64` operations, for
/// all items) is at least [`PARALLEL_MIN_WORK`] and `exec` is not serial.
///
/// Below the threshold or on a serial token, every item runs in order on the
/// calling thread with [`Exec::serial`].
pub fn map_on_pool<R: Send>(
    exec: Exec<'_>,
    n: usize,
    work: usize,
    f: impl Fn(usize, Exec<'_>) -> R + Sync,
) -> Vec<R> {
    if n == 0 {
        return Vec::new();
    }
    if exec.is_serial() || work < PARALLEL_MIN_WORK {
        return (0..n).map(|i| f(i, Exec::serial())).collect();
    }
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    let base = SendMutPtr(slots.as_mut_ptr());
    let fpu = crate::fpu_check::FpuContext::current();
    let f = &f;
    exec.fork(n, |i, child| {
        let val = fpu.run(|| f(i, child));
        // SAFETY: `exec.fork(n, ..)` runs each `i in 0..n` exactly once,
        // so each task writes its own disjoint slot `slots[i]`. `slots`
        // stays alive and exclusively owned until `exec.fork` joins.
        unsafe {
            *base.add(i) = Some(val);
        }
    });
    slots
        .into_iter()
        .map(|r| r.expect("every job has run"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use threadteam::Pool;

    fn assert_f64_bits_eq(lhs: &[f64], rhs: &[f64], ctx: &str) {
        assert_eq!(lhs.len(), rhs.len(), "{ctx}: length mismatch");
        for (i, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}[{i}]: {a:?} ({:#018x}) != {b:?} ({:#018x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    /// `for_each_chunk` hands each chunk its offset in the whole slice, so
    /// the pooled result is bitwise identical to the one computed on the
    /// calling thread.
    #[test]
    fn for_each_chunk_matches_serial() {
        let pool = Pool::builder().threads(4).build().unwrap();
        let fill = |exec: Exec<'_>, work: usize| {
            let mut out = vec![0.0f64; 10_000];
            for_each_chunk(exec, &mut out, work, |start, chunk| {
                for (i, x) in chunk.iter_mut().enumerate() {
                    *x = ((start + i) as f64 * 0.37).sin();
                }
            });
            out
        };
        let serial = fill(Exec::serial(), usize::MAX);
        let below_threshold = fill(Exec::new(&pool, 4).unwrap(), 0);
        let parallel = fill(Exec::new(&pool, 4).unwrap(), usize::MAX);
        assert_f64_bits_eq(&parallel, &serial, "parallel vs serial");
        assert_f64_bits_eq(&below_threshold, &serial, "below_threshold vs serial");
        assert_eq!(serial[9_999].to_bits(), (9_999.0f64 * 0.37).sin().to_bits());
    }

    #[test]
    fn map_on_pool_keeps_the_order() {
        let pool = Pool::builder().threads(4).build().unwrap();
        assert_eq!(
            map_on_pool(Exec::new(&pool, 4).unwrap(), 100, usize::MAX, |i, _| i * i),
            (0..100).map(|i| i * i).collect::<Vec<_>>()
        );
        assert!(map_on_pool(Exec::new(&pool, 4).unwrap(), 0, usize::MAX, |i, _| i).is_empty());
        assert_eq!(
            map_on_pool(Exec::new(&pool, 4).unwrap(), 3, 0, |i, _| i),
            vec![0, 1, 2]
        );
    }

    /// `Exec::serial()` and a budget-1 `Exec` run strictly on the calling thread.
    #[test]
    fn serial_and_budget_one_run_on_calling_thread() {
        let caller = std::thread::current().id();
        let ids = map_on_pool(Exec::serial(), 16, usize::MAX, |_, _| {
            std::thread::current().id()
        });
        assert!(ids.iter().all(|&id| id == caller));

        let pool = Pool::builder()
            .threads(4)
            .thread_name(|i| format!("sve-b1-{i}"))
            .build()
            .unwrap();
        let ids_b1 = map_on_pool(Exec::new(&pool, 1).unwrap(), 16, usize::MAX, |_, _| {
            std::thread::current().id()
        });
        assert!(ids_b1.iter().all(|&id| id == caller));
    }

    /// Work submitted with a pooled `Exec` runs exclusively on that pool's
    /// workers (never on any external or global rayon thread).
    #[test]
    fn uses_only_the_supplied_pool() {
        let pool = Pool::builder()
            .threads(4)
            .thread_name(|i| format!("sve-isolated-{i}"))
            .build()
            .unwrap();
        let names = map_on_pool(Exec::new(&pool, 4).unwrap(), 32, usize::MAX, |_, _| {
            std::thread::current().name().unwrap_or("").to_owned()
        });
        assert!(
            names.iter().all(|n| n.starts_with("sve-isolated-")),
            "unexpected worker thread names: {names:?}"
        );

        let mut chunk_names = vec![String::new(); 64];
        for_each_chunk(
            Exec::new(&pool, 4).unwrap(),
            &mut chunk_names,
            usize::MAX,
            |_, chunk| {
                let name = std::thread::current().name().unwrap_or("").to_owned();
                for slot in chunk.iter_mut() {
                    *slot = name.clone();
                }
            },
        );
        assert!(
            chunk_names.iter().all(|n| n.starts_with("sve-isolated-")),
            "unexpected chunk thread names: {chunk_names:?}"
        );
    }
}
