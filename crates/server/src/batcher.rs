use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use embedroute_core::TokenBatch;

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

pub struct TokenBatcher {
    tx: Option<mpsc::Sender<BatchJob>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl TokenBatcher {
    pub fn new<F>(
        max_batch_items: usize,
        window: Duration,
        stats: Arc<AtomicEmbedStats>,
        dispatch_fn: F,
    ) -> Self
    where
        F: Fn(&[(&[u32], &[u32])]) -> Result<Vec<Vec<f32>>, String> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<BatchJob>();
        let cap = max_batch_items.max(1);
        let worker = thread::spawn(move || {
            while let Ok(first) = rx.recv() {
                let mut group = vec![first];
                let mut total_items = group[0].tokens.len();

                if total_items < cap {
                    let deadline = Instant::now() + window;
                    while total_items < cap {
                        match rx.try_recv() {
                            Ok(job) => {
                                total_items += job.tokens.len();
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
                                        total_items += job.tokens.len();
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
        });

        Self {
            tx: Some(tx),
            worker: Mutex::new(Some(worker)),
        }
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
        drop(self.tx.take());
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
}
