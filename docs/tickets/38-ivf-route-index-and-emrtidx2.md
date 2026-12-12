# Ticket 38: Clustered Two-Level Spherical K-Means IVF Route Index & EMRTIDX2 Snapshots

Status: done

## Goal
Add two-level spherical K-Means (`IVF`) coarse-to-fine route indexing (`RouterConfig.ivf_clusters`, `ivf_nprobe`) and `EMRTIDX2` binary persistence in `embedroute-router` for low-latency routing over `10k-100k+` utterances, with accuracy tests and `router_ivf` vs flat Criterion benchmarks.
