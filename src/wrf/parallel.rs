use std::sync::OnceLock;

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

const THREADS_ENV: &str = "EASYCLIMATE_WRF_RAYON_THREADS";

pub(super) fn pool() -> Result<Option<&'static ThreadPool>, &'static str> {
    static POOL: OnceLock<Result<Option<ThreadPool>, String>> = OnceLock::new();
    POOL.get_or_init(build_pool)
        .as_ref()
        .map(Option::as_ref)
        .map_err(String::as_str)
}

fn build_pool() -> Result<Option<ThreadPool>, String> {
    let threads = match std::env::var(THREADS_ENV) {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|_| format!("{THREADS_ENV} must be a nonnegative integer"))?,
        Err(std::env::VarError::NotPresent) => {
            std::thread::available_parallelism().map_or(1, |count| count.get().min(4))
        }
        Err(err) => return Err(format!("{THREADS_ENV}: {err}")),
    };
    if threads == 0 {
        return Ok(None);
    }
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map(Some)
        .map_err(|err| err.to_string())
}

pub(super) fn fill<T: Send>(
    output: &mut [T],
    pool: Option<&ThreadPool>,
    value_at: impl Fn(usize) -> T + Sync + Send,
) {
    if let Some(pool) = pool {
        pool.install(|| {
            output
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, item)| *item = value_at(index));
        });
    } else {
        for (index, item) in output.iter_mut().enumerate() {
            *item = value_at(index);
        }
    }
}
