use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use embedroute_core::{TokenBatch, Tokenizer};

pub const DEFAULT_BATCHER_QUEUE_CAP: usize = 256;

fn resolve_batcher_queue_cap() -> usize {
    std::env::var("EMBEDROUTE_BATCHER_QUEUE_CAP")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_BATCHER_QUEUE_CAP)
}

struct GpuWorkerConfig<F> {
    max_batch_items: usize,
    max_batch_tokens: usize,
    window: Duration,
    stats: Arc<AtomicEmbedStats>,
    healthy: Arc<AtomicBool>,
    queue_depth: Arc<AtomicUsize>,
    rx: mpsc::Receiver<BatchJob>,
    dispatch_fn: F,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BatcherStats {
    pub batches_total: u64,
    pub vectors_total: u64,
    pub embed_duration_seconds: f64,
}

#[derive(Default)]
pub struct AtomicEmbedStats {
    batches_total: AtomicU64,
    vectors_total: AtomicU64,
    embed_duration_nanos: AtomicU64,
}

impl AtomicEmbedStats {
    pub fn record(&self, vectors: usize, elapsed: Duration) {
        self.batches_total.fetch_add(1, Ordering::Relaxed);
        self.vectors_total
            .fetch_add(vectors as u64, Ordering::Relaxed);
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        self.embed_duration_nanos
            .fetch_add(nanos, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> BatcherStats {
        BatcherStats {
            batches_total: self.batches_total.load(Ordering::Relaxed),
            vectors_total: self.vectors_total.load(Ordering::Relaxed),
            embed_duration_seconds: (self.embed_duration_nanos.load(Ordering::Relaxed) as f64)
                / 1_000_000_000.0,
        }
    }
}

struct BatchJob {
    tokens: Vec<TokenBatch>,
    reply: mpsc::SyncSender<Result<Vec<Vec<f32>>, String>>,
}

struct RawBatchJob {
    texts: Vec<String>,
    reply: mpsc::SyncSender<Result<Vec<Vec<f32>>, String>>,
}

pub struct TokenBatcher {
    tx: Option<mpsc::SyncSender<BatchJob>>,
    raw_tx: Option<mpsc::SyncSender<RawBatchJob>>,
    healthy: Arc<AtomicBool>,
    queue_depth: Arc<AtomicUsize>,
    rejected_total: Arc<AtomicU64>,
    worker: Mutex<Option<JoinHandle<()>>>,
    tok_worker: Mutex<Option<JoinHandle<()>>>,
}

impl TokenBatcher {
    pub fn with_token_budget<F>(
        max_batch_items: usize,
        max_batch_tokens: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        Self::with_token_budget_and_queue_cap(
            max_batch_items,
            max_batch_tokens,
            resolve_batcher_queue_cap(),
            window,
            stats,
            dispatch_fn,
        )
    }

    pub fn with_token_budget_and_queue_cap<F>(
        max_batch_items: usize,
        max_batch_tokens: usize,
        queue_cap: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        let cap = queue_cap.max(1);
        let (tx, rx) = mpsc::sync_channel::<BatchJob>(cap);
        let healthy = Arc::new(AtomicBool::new(true));
        let queue_depth = Arc::new(AtomicUsize::new(0));
        let rejected_total = Arc::new(AtomicU64::new(0));
        let worker = Self::spawn_gpu_worker(GpuWorkerConfig {
            max_batch_items,
            max_batch_tokens,
            window,
            stats,
            healthy: healthy.clone(),
            queue_depth: queue_depth.clone(),
            rx,
            dispatch_fn,
        });
        Self {
            tx: Some(tx),
            raw_tx: None,
            healthy,
            queue_depth,
            rejected_total,
            worker: Mutex::new(Some(worker)),
            tok_worker: Mutex::new(None),
        }
    }

    pub fn new<F>(
        max_batch_items: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        Self::with_token_budget(max_batch_items, usize::MAX, window, stats, dispatch_fn)
    }

    pub fn with_tokenizer<F>(
        max_batch_items: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        tokenizer: Arc<dyn Tokenizer>,
        max_seq_len: usize,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        Self::with_tokenizer_and_budget(
            max_batch_items,
            usize::MAX,
            window,
            stats,
            tokenizer,
            max_seq_len,
            dispatch_fn,
        )
    }

    pub fn with_tokenizer_and_budget<F>(
        max_batch_items: usize,
        max_batch_tokens: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        tokenizer: Arc<dyn Tokenizer>,
        max_seq_len: usize,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        let cap = resolve_batcher_queue_cap();
        let (tx, rx) = mpsc::sync_channel::<BatchJob>(cap);
        let healthy = Arc::new(AtomicBool::new(true));
        let queue_depth = Arc::new(AtomicUsize::new(0));
        let rejected_total = Arc::new(AtomicU64::new(0));
        let worker = Self::spawn_gpu_worker(GpuWorkerConfig {
            max_batch_items,
            max_batch_tokens,
            window,
            stats,
            healthy: healthy.clone(),
            queue_depth: queue_depth.clone(),
            rx,
            dispatch_fn,
        });
        let (raw_tx, raw_rx) = mpsc::sync_channel::<RawBatchJob>(cap);
        let gpu_tx = tx.clone();
        let tok_healthy = healthy.clone();
        let tok_depth = queue_depth.clone();
        let tok_worker = thread::spawn(move || {
            while let Ok(raw) = raw_rx.recv() {
                let encoded = catch_unwind(AssertUnwindSafe(|| {
                    raw.texts
                        .iter()
                        .map(|t| tokenizer.encode(t, max_seq_len))
                        .collect::<Vec<TokenBatch>>()
                }));
                let tokens = match encoded {
                    Ok(t) => t,
                    Err(payload) => {
                        let msg = crate::panic_payload_message(&*payload, "unknown panic payload");
                        tracing::error!(error = %msg, "pre-tokenization worker panicked");
                        tok_healthy.store(false, Ordering::Release);
                        tok_depth.fetch_sub(1, Ordering::Relaxed);
                        let _ = raw
                            .reply
                            .send(Err(format!("pre-tokenization worker panicked: {msg}")));
                        break;
                    }
                };
                if let Err(err) = gpu_tx.send(BatchJob {
                    tokens,
                    reply: raw.reply,
                }) {
                    tok_depth.fetch_sub(1, Ordering::Relaxed);
                    let _ = err
                        .0
                        .reply
                        .send(Err("micro-batcher GPU worker stopped".to_string()));
                    break;
                }
            }
        });
        Self {
            tx: Some(tx),
            raw_tx: Some(raw_tx),
            healthy,
            queue_depth,
            rejected_total,
            worker: Mutex::new(Some(worker)),
            tok_worker: Mutex::new(Some(tok_worker)),
        }
    }

    fn job_tokens(job: &BatchJob) -> usize {
        job.tokens
            .iter()
            .map(|b| b.attention_mask.iter().filter(|&&m| m != 0).count().max(1))
            .sum::<usize>()
    }

    fn spawn_gpu_worker<F>(cfg: GpuWorkerConfig<F>) -> JoinHandle<()>
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        let GpuWorkerConfig {
            max_batch_items,
            max_batch_tokens,
            window,
            stats,
            healthy,
            queue_depth,
            rx,
            dispatch_fn,
        } = cfg;
        let cap = max_batch_items.max(1);
        let tok_cap = max_batch_tokens.max(1);
        thread::spawn(move || {
            let mut deferred: Option<BatchJob> = None;
            loop {
                let first = match deferred.take() {
                    Some(job) => job,
                    None => match rx.recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    },
                };
                let mut total_tokens = Self::job_tokens(&first);
                let mut total_items = first.tokens.len();
                let mut group = vec![first];

                if total_items < cap && total_tokens < tok_cap {
                    let deadline = Instant::now() + window;
                    while total_items < cap && total_tokens < tok_cap {
                        match rx.try_recv() {
                            Ok(job) => {
                                let jt = Self::job_tokens(&job);
                                if total_items + job.tokens.len() > cap
                                    || total_tokens.saturating_add(jt) > tok_cap
                                {
                                    deferred = Some(job);
                                    break;
                                }
                                total_items += job.tokens.len();
                                total_tokens += jt;
                                group.push(job);
                            }
                            Err(mpsc::TryRecvError::Empty) => {
                                if window.is_zero() {
                                    break;
                                }
                                let Some(rem) = deadline.checked_duration_since(Instant::now())
                                else {
                                    break;
                                };
                                if rem.is_zero() {
                                    break;
                                }
                                match rx.recv_timeout(rem) {
                                    Ok(job) => {
                                        let jt = Self::job_tokens(&job);
                                        if total_items + job.tokens.len() > cap
                                            || total_tokens.saturating_add(jt) > tok_cap
                                        {
                                            deferred = Some(job);
                                            break;
                                        }
                                        total_items += job.tokens.len();
                                        total_tokens += jt;
                                        group.push(job);
                                    }
                                    Err(_) => break,
                                }
                            }
                            Err(mpsc::TryRecvError::Disconnected) => break,
                        }
                    }
                }

                let slices: Vec<(&[u32], &[u32])> = group
                    .iter()
                    .flat_map(|job| {
                        job.tokens
                            .iter()
                            .map(|b| (b.input_ids.as_slice(), b.attention_mask.as_slice()))
                    })
                    .collect();

                let start = Instant::now();
                let call_res = catch_unwind(AssertUnwindSafe(|| dispatch_fn(&slices)));
                let panicked = call_res.is_err();
                let res = match call_res {
                    Ok(inner) => inner,
                    Err(payload) => {
                        let msg = crate::panic_payload_message(&*payload, "unknown panic payload");
                        tracing::error!(error = %msg, "micro-batcher GPU worker panicked");
                        healthy.store(false, Ordering::Release);
                        Err(format!("gpu worker panicked: {msg}"))
                    }
                };
                if let Ok(ref vecs) = res {
                    stats.record(vecs.len(), start.elapsed());
                }

                let group_len = group.len();
                queue_depth.fetch_sub(group_len, Ordering::Relaxed);
                match res {
                    Ok(mut vecs) => {
                        for job in group {
                            let count = job.tokens.len();
                            let chunk = vecs.drain(..count.min(vecs.len())).collect::<Vec<_>>();
                            let _ = job.reply.send(Ok(chunk));
                        }
                    }
                    Err(err) => {
                        for job in group {
                            let _ = job.reply.send(Err(err.clone()));
                        }
                    }
                }
                if panicked {
                    if let Some(job) = deferred.take() {
                        queue_depth.fetch_sub(1, Ordering::Relaxed);
                        let _ = job
                            .reply
                            .send(Err("gpu worker panicked and stopped".to_string()));
                    }
                    while let Ok(job) = rx.try_recv() {
                        queue_depth.fetch_sub(1, Ordering::Relaxed);
                        let _ = job
                            .reply
                            .send(Err("gpu worker panicked and stopped".to_string()));
                    }
                    break;
                }
            }
        })
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn queue_depth(&self) -> usize {
        self.queue_depth.load(Ordering::Relaxed)
    }

    pub fn rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }

    pub fn submit_texts(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let Some(raw_tx) = &self.raw_tx else {
            return Err("pipelined pre-tokenizer is not enabled".to_string());
        };
        if !self.is_healthy() {
            return Err("micro-batcher worker is unhealthy".to_string());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.queue_depth.fetch_add(1, Ordering::Relaxed);
        match raw_tx.try_send(RawBatchJob {
            texts,
            reply: reply_tx,
        }) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                self.queue_depth.fetch_sub(1, Ordering::Relaxed);
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
                return Err("micro-batcher queue is full".to_string());
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.queue_depth.fetch_sub(1, Ordering::Relaxed);
                self.healthy.store(false, Ordering::Release);
                return Err("pre-tokenization worker stopped".to_string());
            }
        }
        reply_rx
            .recv()
            .map_err(|_| "micro-batcher reply channel closed".to_string())?
    }

    pub fn has_pipelined_tokenizer(&self) -> bool {
        self.raw_tx.is_some()
    }

    pub fn submit(&self, tokens: Vec<TokenBatch>) -> Result<Vec<Vec<f32>>, String> {
        let Some(tx) = &self.tx else {
            return Err("micro-batcher is shutting down".to_string());
        };
        if !self.is_healthy() {
            return Err("micro-batcher worker is unhealthy".to_string());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.queue_depth.fetch_add(1, Ordering::Relaxed);
        match tx.try_send(BatchJob {
            tokens,
            reply: reply_tx,
        }) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(_)) => {
                self.queue_depth.fetch_sub(1, Ordering::Relaxed);
                self.rejected_total.fetch_add(1, Ordering::Relaxed);
                return Err("micro-batcher queue is full".to_string());
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                self.queue_depth.fetch_sub(1, Ordering::Relaxed);
                self.healthy.store(false, Ordering::Release);
                return Err("micro-batcher worker stopped".to_string());
            }
        }
        reply_rx
            .recv()
            .map_err(|_| "micro-batcher reply channel closed".to_string())?
    }
}

impl Drop for TokenBatcher {
    fn drop(&mut self) {
        drop(self.raw_tx.take());
        drop(self.tx.take());
        if let Ok(mut guard) = self.tok_worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;

    #[test]
    fn coalesces_concurrent_requests_within_window() {
        let stats = Arc::new(AtomicEmbedStats::default());
        let batcher = Arc::new(TokenBatcher::new(
            16,
            Duration::from_millis(25),
            stats.clone(),
            |slices| Ok(slices.iter().map(|(ids, _)| vec![ids[0] as f32]).collect()),
        ));

        let n = 4_usize;
        let barrier = Arc::new(Barrier::new(n));
        let mut handles = Vec::with_capacity(n);
        for idx in 0..n {
            let b = batcher.clone();
            let bar = barrier.clone();
            handles.push(thread::spawn(move || {
                bar.wait();
                b.submit(vec![TokenBatch {
                    input_ids: vec![(idx as u32) + 10],
                    attention_mask: vec![1],
                }])
                .unwrap()
            }));
        }

        for (idx, h) in handles.into_iter().enumerate() {
            let out = h.join().unwrap();
            assert_eq!(out, vec![vec![(idx as f32) + 10.0]]);
        }

        let snap = stats.snapshot();
        assert_eq!(snap.vectors_total, 4);
        assert!(snap.batches_total < 4);
    }

    #[test]
    fn pipelined_tokenizer_worker_processes_concurrent_text_batches() {
        use embedroute_core::WordPieceTokenizer;

        let tok = Arc::new(
            WordPieceTokenizer::from_vocab_str("[PAD]\n[UNK]\n[CLS]\n[SEP]\ngpu\nshader\n")
                .unwrap(),
        );
        let stats = Arc::new(AtomicEmbedStats::default());
        let batcher = TokenBatcher::with_tokenizer(
            8,
            Duration::from_millis(10),
            stats.clone(),
            tok,
            16,
            |slices| {
                Ok(slices
                    .iter()
                    .map(|(ids, _)| vec![ids.len() as f32])
                    .collect())
            },
        );
        assert!(batcher.has_pipelined_tokenizer());
        let out = batcher
            .submit_texts(vec!["gpu".to_string(), "gpu shader".to_string()])
            .unwrap();
        assert_eq!(out, vec![vec![3.0], vec![4.0]]);
    }

    #[test]
    fn continuous_batcher_respects_max_token_budget_and_defers_overflow() {
        let stats = Arc::new(AtomicEmbedStats::default());
        let batcher = Arc::new(TokenBatcher::with_token_budget(
            16,
            5,
            Duration::from_millis(30),
            stats.clone(),
            |slices| {
                Ok(slices
                    .iter()
                    .map(|(ids, _)| vec![ids.len() as f32])
                    .collect())
            },
        ));

        let b1 = batcher.clone();
        let b2 = batcher.clone();
        let h1 = thread::spawn(move || {
            b1.submit(vec![TokenBatch {
                input_ids: vec![1, 2, 3],
                attention_mask: vec![1, 1, 1],
            }])
            .unwrap()
        });
        let h2 = thread::spawn(move || {
            b2.submit(vec![TokenBatch {
                input_ids: vec![4, 5, 6, 7],
                attention_mask: vec![1, 1, 1, 1],
            }])
            .unwrap()
        });
        assert_eq!(h1.join().unwrap(), vec![vec![3.0]]);
        assert_eq!(h2.join().unwrap(), vec![vec![4.0]]);
        assert_eq!(stats.snapshot().batches_total, 2);
        assert_eq!(batcher.queue_depth(), 0);
        assert_eq!(batcher.rejected_total(), 0);
        assert!(batcher.is_healthy());
    }

    #[test]
    fn bounded_batcher_rejects_when_queue_full() {
        let stats = Arc::new(AtomicEmbedStats::default());
        let (block_tx, block_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(Some(entered_tx));
        let block_rx = Mutex::new(block_rx);

        let batcher = Arc::new(TokenBatcher::with_token_budget_and_queue_cap(
            1,
            usize::MAX,
            1,
            Duration::from_millis(0),
            stats,
            move |_| {
                if let Ok(mut g) = entered_tx.lock()
                    && let Some(tx) = g.take()
                {
                    let _ = tx.send(());
                }
                if let Ok(rx) = block_rx.lock() {
                    let _ = rx.recv();
                }
                Ok(vec![vec![1.0]])
            },
        ));

        let b1 = batcher.clone();
        let h1 = thread::spawn(move || {
            b1.submit(vec![TokenBatch {
                input_ids: vec![1],
                attention_mask: vec![1],
            }])
        });
        entered_rx.recv().unwrap();

        let b2 = batcher.clone();
        let h2 = thread::spawn(move || {
            b2.submit(vec![TokenBatch {
                input_ids: vec![2],
                attention_mask: vec![1],
            }])
        });
        // Wait until h2 has filled the 1-slot bounded queue.
        let deadline = Instant::now() + Duration::from_secs(2);
        while batcher.queue_depth() < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(batcher.queue_depth() >= 2);

        let err = batcher
            .submit(vec![TokenBatch {
                input_ids: vec![3],
                attention_mask: vec![1],
            }])
            .unwrap_err();
        assert!(err.contains("queue is full"), "unexpected error: {err}");
        assert_eq!(batcher.rejected_total(), 1);

        let _ = block_tx.send(());
        let _ = block_tx.send(());
        assert!(h1.join().unwrap().is_ok());
        assert!(h2.join().unwrap().is_ok());
        assert_eq!(batcher.queue_depth(), 0);
    }

    #[test]
    fn batcher_catches_worker_panic_and_marks_unhealthy() {
        let stats = Arc::new(AtomicEmbedStats::default());
        let batcher = TokenBatcher::with_token_budget_and_queue_cap(
            4,
            usize::MAX,
            4,
            Duration::from_millis(0),
            stats,
            |_| panic!("simulated gpu panic"),
        );
        let err = batcher
            .submit(vec![TokenBatch {
                input_ids: vec![1, 2],
                attention_mask: vec![1, 1],
            }])
            .unwrap_err();
        assert!(err.contains("panicked"), "unexpected error: {err}");
        assert!(!batcher.is_healthy());
        let err2 = batcher
            .submit(vec![TokenBatch {
                input_ids: vec![1, 2],
                attention_mask: vec![1, 1],
            }])
            .unwrap_err();
        assert!(
            err2.contains("unhealthy") || err2.contains("stopped"),
            "unexpected second error: {err2}"
        );
    }
}
