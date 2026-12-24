use std::sync::atomic::{AtomicU64, Ordering};

pub const LATENCY_BUCKETS_MS: [u64; 11] = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000];

pub struct GatewayMetrics {
    latency_buckets: [AtomicU64; 12],
    latency_sum_us: AtomicU64,
    latency_count: AtomicU64,
    pub gateway_requests_total: AtomicU64,
    pub gateway_cache_hits_total: AtomicU64,
    pub gateway_upstream_errors_total: AtomicU64,
    pub gateway_saved_tokens_est_total: AtomicU64,
    pub tenant_rate_limited_total: AtomicU64,
}

impl Default for GatewayMetrics {
    fn default() -> Self {
        Self {
            latency_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            latency_sum_us: AtomicU64::new(0),
            latency_count: AtomicU64::new(0),
            gateway_requests_total: AtomicU64::new(0),
            gateway_cache_hits_total: AtomicU64::new(0),
            gateway_upstream_errors_total: AtomicU64::new(0),
            gateway_saved_tokens_est_total: AtomicU64::new(0),
            tenant_rate_limited_total: AtomicU64::new(0),
        }
    }
}

impl GatewayMetrics {
    pub fn observe_latency_ms(&self, ms: f64) {
        let safe_ms = if ms.is_finite() && ms >= 0.0 { ms } else { 0.0 };
        let mut idx = LATENCY_BUCKETS_MS.len();
        for (i, &bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            if safe_ms <= bound as f64 {
                idx = i;
                break;
            }
        }
        self.latency_buckets[idx].fetch_add(1, Ordering::Relaxed);
        let us = (safe_ms * 1000.0).round() as u64;
        self.latency_sum_us.fetch_add(us, Ordering::Relaxed);
        self.latency_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn render_prometheus(&self) -> String {
        let mut out = String::new();
        out.push_str("# TYPE embedroute_http_request_duration_ms histogram\n");
        let mut cumulative = 0_u64;
        for (i, &bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            cumulative += self.latency_buckets[i].load(Ordering::Relaxed);
            out.push_str(&format!(
                "embedroute_http_request_duration_ms_bucket{{le=\"{bound}\"}} {cumulative}\n"
            ));
        }
        cumulative += self.latency_buckets[LATENCY_BUCKETS_MS.len()].load(Ordering::Relaxed);
        out.push_str(&format!(
            "embedroute_http_request_duration_ms_bucket{{le=\"+Inf\"}} {cumulative}\n"
        ));
        let sum_ms = self.latency_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        let count = self.latency_count.load(Ordering::Relaxed);
        out.push_str(&format!(
            "embedroute_http_request_duration_ms_sum {sum_ms:.3}\n\
             embedroute_http_request_duration_ms_count {count}\n\
             # TYPE embedroute_gateway_requests_total counter\n\
             embedroute_gateway_requests_total {}\n\
             # TYPE embedroute_gateway_cache_hits_total counter\n\
             embedroute_gateway_cache_hits_total {}\n\
             # TYPE embedroute_gateway_upstream_errors_total counter\n\
             embedroute_gateway_upstream_errors_total {}\n\
             # TYPE embedroute_gateway_saved_tokens_est_total counter\n\
             embedroute_gateway_saved_tokens_est_total {}\n\
             # TYPE embedroute_tenant_rate_limited_total counter\n\
             embedroute_tenant_rate_limited_total {}\n",
            self.gateway_requests_total.load(Ordering::Relaxed),
            self.gateway_cache_hits_total.load(Ordering::Relaxed),
            self.gateway_upstream_errors_total.load(Ordering::Relaxed),
            self.gateway_saved_tokens_est_total.load(Ordering::Relaxed),
            self.tenant_rate_limited_total.load(Ordering::Relaxed),
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_accumulates_buckets_and_counters() {
        let m = GatewayMetrics::default();
        m.observe_latency_ms(0.5);
        m.observe_latency_ms(12.0);
        m.observe_latency_ms(9000.0);
        m.gateway_cache_hits_total.fetch_add(2, Ordering::Relaxed);
        let text = m.render_prometheus();
        assert!(text.contains("embedroute_http_request_duration_ms_bucket{le=\"1\"} 1"));
        assert!(text.contains("embedroute_http_request_duration_ms_bucket{le=\"25\"} 2"));
        assert!(text.contains("embedroute_http_request_duration_ms_bucket{le=\"+Inf\"} 3"));
        assert!(text.contains("embedroute_http_request_duration_ms_count 3"));
        assert!(text.contains("embedroute_gateway_cache_hits_total 2"));
    }
}
