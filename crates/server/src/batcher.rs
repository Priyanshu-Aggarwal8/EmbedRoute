use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use embedroute_core::{TokenBatch, Tokenizer};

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
    tx: Option<mpsc::Sender<BatchJob>>,
    raw_tx: Option<mpsc::Sender<RawBatchJob>>,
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
        let (tx, rx) = mpsc::channel::<BatchJob>();
        let worker = Self::spawn_gpu_worker(
            max_batch_items,
            max_batch_tokens,
            window,
            stats,
            rx,
            dispatch_fn,
        );
        Self {
            tx: Some(tx),
            raw_tx: None,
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
        let (tx, rx) = mpsc::channel::<BatchJob>();
        let worker = Self::spawn_gpu_worker(
            max_batch_items,
            max_batch_tokens,
            window,
            stats,
            rx,
            dispatch_fn,
        );
        let (raw_tx, raw_rx) = mpsc::channel::<RawBatchJob>();
        let gpu_tx = tx.clone();
        let tok_worker = thread::spawn(move || {
            while let Ok(raw) = raw_rx.recv() {
                let tokens: Vec<TokenBatch> = raw
                    .texts
                    .iter()
                    .map(|t| tokenizer.encode(t, max_seq_len))
                    .collect();
                if gpu_tx
                    .send(BatchJob {
                        tokens,
                        reply: raw.reply,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            tx: Some(tx),
            raw_tx: Some(raw_tx),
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

    fn spawn_gpu_worker<F>(
        max_batch_items: usize,
        max_batch_tokens: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        rx: mpsc::Receiver<BatchJob>,
        dispatch_fn: F,
    ) -> JoinHandle<()>
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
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
                let res = dispatch_fn(&slices);
                if let Ok(ref vecs) = res {
                    stats.record(vecs.len(), start.elapsed());
                }

                match res {
                    Ok(mut vecs) => {
                        let mut offset = 0_usize;
                        for job in group {
                            let count = job.tokens.len();
                            let chunk = vecs.drain(..count.min(vecs.len())).collect::<Vec<_>>();
                            offset += chunk.len();
                            let _ = job.reply.send(Ok(chunk));
                        }
                        let _ = offset;
                    }
                    Err(err) => {
                        for job in group {
                            let _ = job.reply.send(Err(err.clone()));
                        }
                    }
                }
            }
        })
    }

    pub fn submit_texts(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let Some(raw_tx) = &self.raw_tx else {
            return Err("pipelined pre-tokenizer is not enabled".to_string());
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        raw_tx
            .send(RawBatchJob {
                texts,
                reply: reply_tx,
            })
            .map_err(|_| "pre-tokenization worker stopped".to_string())?;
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
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(BatchJob {
            tokens,
            reply: reply_tx,
        })
        .map_err(|_| "micro-batcher worker stopped".to_string())?;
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
    }
}
