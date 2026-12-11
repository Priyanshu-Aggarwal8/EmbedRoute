# Ticket 26: Persistent Binary Route Index (`routes.idx`)

Status: done

## Goal
Allow `SemanticRouter` to serialize and deserialize pre-embedded utterance matrices (`EMBEDROUTE_ROUTE_INDEX`), skipping cold-start re-embedding when routes, prefixes, and model identity match while automatically refreshing when stale.

## Acceptance Criteria
1. `SemanticRouter::save_index` / `SemanticRouter::from_index_or_build` checks magic/version header, embedding dimension, and deterministic route+prefix fingerprint.
2. Matching cache loads skip `embedder.embed_batch` completely (`0` startup model invocations).
3. Modifying routes, thresholds, or prefixes invalidates stale snapshots automatically and regenerates the index.
