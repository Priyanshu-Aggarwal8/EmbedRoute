import argparse
import csv
import json
import random
import sys
import tempfile
from pathlib import Path


def _pick(row: dict, *keys: str):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _format_doc_text(title: object, text: object) -> str:
    parts = []
    for raw in (title, text):
        if raw is None:
            continue
        cleaned = str(raw).strip()
        if cleaned:
            parts.append(cleaned)
    return "\n".join(parts)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(item)
    return rows


def _load_doc_records(path: Path) -> tuple[list[str], dict[str, str]]:
    doc_ids: list[str] = []
    docs_by_id: dict[str, str] = {}
    for row in _read_jsonl(path):
        raw_id = _pick(row, "_id", "id")
        if raw_id is None:
            continue
        doc_id = str(raw_id).strip()
        text = _format_doc_text(row.get("title"), row.get("text"))
        if not doc_id or not text:
            continue
        if doc_id not in docs_by_id:
            doc_ids.append(doc_id)
        docs_by_id[doc_id] = text
    return doc_ids, docs_by_id


def _load_query_records(path: Path) -> tuple[list[str], dict[str, str]]:
    query_ids: list[str] = []
    queries_by_id: dict[str, str] = {}
    for row in _read_jsonl(path):
        raw_id = _pick(row, "_id", "id")
        raw_text = _pick(row, "text", "query")
        if raw_id is None or raw_text is None:
            continue
        query_id = str(raw_id).strip()
        text = str(raw_text).strip()
        if not query_id or not text:
            continue
        if query_id not in queries_by_id:
            query_ids.append(query_id)
        queries_by_id[query_id] = text
    return query_ids, queries_by_id


def _build_queries_from_qrels(
    query_ids: list[str],
    queries_by_id: dict[str, str],
    docs_by_id: dict[str, str],
    qrel_pairs: list[tuple[str, str, float]],
) -> tuple[list[dict], int]:
    rel_by_qid: dict[str, list[str]] = {}
    seen_by_qid: dict[str, set[str]] = {}
    skipped_orphans = 0

    for qid, did, score in qrel_pairs:
        if score <= 0:
            continue
        if qid not in queries_by_id or did not in docs_by_id:
            skipped_orphans += 1
            continue
        seen = seen_by_qid.setdefault(qid, set())
        if did not in seen:
            seen.add(did)
            rel_by_qid.setdefault(qid, []).append(did)

    queries: list[dict] = []
    for qid in query_ids:
        relevant_ids = rel_by_qid.get(qid)
        if not relevant_ids:
            continue
        queries.append({"query": queries_by_id[qid], "relevant_ids": relevant_ids})
    return queries, skipped_orphans


def _load_beir(input_dir: Path) -> tuple[list[str], dict[str, str], list[dict], int]:
    doc_ids, docs_by_id = _load_doc_records(input_dir / "corpus.jsonl")
    query_ids, queries_by_id = _load_query_records(input_dir / "queries.jsonl")

    qrels_path = input_dir / "qrels" / "test.tsv"
    qrel_pairs: list[tuple[str, str, float]] = []
    with qrels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            norm = {
                str(k).strip(): (str(v).strip() if v is not None else "")
                for k, v in row.items()
                if k is not None
            }
            qid = norm.get("query-id", "")
            did = norm.get("corpus-id", "")
            raw_score = norm.get("score", "")
            if not qid or not did or not raw_score:
                continue
            qrel_pairs.append((qid, did, float(raw_score)))

    queries, skipped_orphans = _build_queries_from_qrels(
        query_ids, queries_by_id, docs_by_id, qrel_pairs
    )
    return doc_ids, docs_by_id, queries, skipped_orphans


def _load_mteb_subset_jsonl(
    input_path: Path,
) -> tuple[list[str], dict[str, str], list[dict], int]:
    doc_ids: list[str] = []
    docs_by_id: dict[str, str] = {}
    raw_queries: list[tuple[str, list[str]]] = []

    for row in _read_jsonl(input_path):
        documents = row.get("documents", [])
        if not isinstance(documents, list):
            raise ValueError(f"{input_path}: 'documents' must be a list")
        for doc in documents:
            if not isinstance(doc, dict):
                continue
            raw_id = _pick(doc, "id", "_id")
            if raw_id is None:
                continue
            doc_id = str(raw_id).strip()
            text = _format_doc_text(doc.get("title"), doc.get("text"))
            if not doc_id or not text:
                continue
            if doc_id not in docs_by_id:
                doc_ids.append(doc_id)
            docs_by_id[doc_id] = text

        queries = row.get("queries", [])
        if not isinstance(queries, list):
            raise ValueError(f"{input_path}: 'queries' must be a list")
        for query in queries:
            if not isinstance(query, dict):
                continue
            raw_text = _pick(query, "query", "text")
            raw_rel = query.get("relevant_ids", [])
            if raw_text is None or not isinstance(raw_rel, list):
                continue
            query_text = str(raw_text).strip()
            if not query_text:
                continue
            rel_ids = [str(did).strip() for did in raw_rel if did is not None and str(did).strip()]
            raw_queries.append((query_text, rel_ids))

    skipped_orphans = 0
    resolved_queries: list[dict] = []
    for query_text, rel_ids in raw_queries:
        seen: set[str] = set()
        kept: list[str] = []
        for did in rel_ids:
            if did not in docs_by_id:
                skipped_orphans += 1
                continue
            if did not in seen:
                seen.add(did)
                kept.append(did)
        if kept:
            resolved_queries.append({"query": query_text, "relevant_ids": kept})

    return doc_ids, docs_by_id, resolved_queries, skipped_orphans


def _load_mteb(input_path: Path) -> tuple[list[str], dict[str, str], list[dict], int]:
    if input_path.is_file():
        return _load_mteb_subset_jsonl(input_path)

    doc_ids, docs_by_id = _load_doc_records(input_path / "corpus.jsonl")
    query_ids, queries_by_id = _load_query_records(input_path / "queries.jsonl")

    qrels_path = input_path / "qrels.jsonl"
    if not qrels_path.exists():
        qrels_path = input_path / "qrels" / "test.jsonl"

    qrel_pairs: list[tuple[str, str, float]] = []
    for row in _read_jsonl(qrels_path):
        raw_qid = _pick(row, "query-id", "query_id", "qid")
        raw_did = _pick(row, "corpus-id", "corpus_id", "doc_id", "did")
        if raw_qid is None or raw_did is None:
            continue
        raw_score = _pick(row, "score", "relevance")
        score = float(raw_score) if raw_score is not None else 1.0
        qrel_pairs.append((str(raw_qid).strip(), str(raw_did).strip(), score))

    queries, skipped_orphans = _build_queries_from_qrels(
        query_ids, queries_by_id, docs_by_id, qrel_pairs
    )
    return doc_ids, docs_by_id, queries, skipped_orphans


def _subsample_corpus(
    doc_ids: list[str],
    docs_by_id: dict[str, str],
    queries: list[dict],
    seed: int,
    max_queries: int | None,
    max_docs: int | None,
) -> dict:
    if max_queries is not None and max_queries < 0:
        raise ValueError("--max-queries must be >= 0")
    if max_docs is not None and max_docs < 0:
        raise ValueError("--max-docs must be >= 0")

    rng = random.Random(seed)

    if max_queries is not None and len(queries) > max_queries:
        chosen = sorted(rng.sample(range(len(queries)), max_queries))
        selected_queries = [queries[idx] for idx in chosen]
    else:
        selected_queries = list(queries)

    required_ids: set[str] = set()
    for query in selected_queries:
        for did in query["relevant_ids"]:
            if did in docs_by_id:
                required_ids.add(did)

    if max_docs is not None and len(docs_by_id) > max_docs:
        selected_ids = set(required_ids)
        remaining_slots = max_docs - len(selected_ids)
        if remaining_slots > 0:
            distractors = [did for did in doc_ids if did not in required_ids]
            if remaining_slots < len(distractors):
                selected_ids.update(rng.sample(distractors, remaining_slots))
            else:
                selected_ids.update(distractors)
    else:
        selected_ids = set(doc_ids)

    documents = [
        {"id": did, "text": docs_by_id[did]} for did in doc_ids if did in selected_ids
    ]
    return {"documents": documents, "queries": selected_queries}


def convert_corpus(
    input_path: Path,
    output_path: Path,
    fmt: str,
    seed: int = 0,
    max_queries: int | None = None,
    max_docs: int | None = None,
) -> tuple[dict, int]:
    if fmt == "beir":
        doc_ids, docs_by_id, queries, skipped_orphans = _load_beir(input_path)
    elif fmt == "mteb":
        doc_ids, docs_by_id, queries, skipped_orphans = _load_mteb(input_path)
    else:
        raise ValueError(f"unsupported format: {fmt}")

    corpus = _subsample_corpus(doc_ids, docs_by_id, queries, seed, max_queries, max_docs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(corpus, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    n_docs = len(corpus["documents"])
    n_queries = len(corpus["queries"])
    avg_rel = (
        sum(len(q["relevant_ids"]) for q in corpus["queries"]) / n_queries
        if n_queries
        else 0.0
    )
    print(
        f"wrote {n_docs} docs, {n_queries} queries, "
        f"avg_relevant={avg_rel:.2f}, skipped_orphan_qrels={skipped_orphans}",
        file=sys.stderr,
    )
    return corpus, skipped_orphans


def _validate_corpus_schema(corpus: dict) -> None:
    if set(corpus.keys()) != {"documents", "queries"}:
        raise AssertionError(f"unexpected top-level keys: {set(corpus.keys())}")
    documents = corpus["documents"]
    queries = corpus["queries"]
    if not isinstance(documents, list) or not isinstance(queries, list):
        raise AssertionError("documents and queries must be lists")

    doc_ids: set[str] = set()
    for doc in documents:
        if set(doc.keys()) != {"id", "text"}:
            raise AssertionError(f"unexpected document keys: {set(doc.keys())}")
        if not isinstance(doc["id"], str) or not doc["id"].strip():
            raise AssertionError("document id must be non-empty string")
        if not isinstance(doc["text"], str) or not doc["text"].strip():
            raise AssertionError("document text must be non-empty string")
        if doc["id"] in doc_ids:
            raise AssertionError(f"duplicate document id: {doc['id']}")
        doc_ids.add(doc["id"])

    for query in queries:
        if set(query.keys()) != {"query", "relevant_ids"}:
            raise AssertionError(f"unexpected query keys: {set(query.keys())}")
        if not isinstance(query["query"], str) or not query["query"].strip():
            raise AssertionError("query text must be non-empty string")
        rel_ids = query["relevant_ids"]
        if not isinstance(rel_ids, list) or not rel_ids:
            raise AssertionError("relevant_ids must be non-empty list")
        if len(set(rel_ids)) != len(rel_ids):
            raise AssertionError(f"duplicate relevant_ids in query: {rel_ids}")
        for did in rel_ids:
            if not isinstance(did, str) or did not in doc_ids:
                raise AssertionError(f"missing relevant doc id {did!r}")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        beir_dir = root / "beir"
        _write_jsonl(
            beir_dir / "corpus.jsonl",
            [
                {"_id": "d1", "title": "Vulkan Compute", "text": "Shader execution model."},
                {"_id": "d2", "title": "", "text": "Clustered IVF routing index."},
                {"_id": "d3", "title": "   ", "text": "   "},
                {"_id": "d4", "title": "INT4 Quant", "text": "Group-wise weight packing."},
                {"_id": "d5", "title": "Caching", "text": "Semantic cache lookup."},
                {"_id": "d6", "title": "Billing", "text": "Update corporate card details."},
            ],
        )
        _write_jsonl(
            beir_dir / "queries.jsonl",
            [
                {"_id": "q1", "text": "How do Vulkan shaders run?"},
                {"_id": "q2", "text": "Low latency routing index"},
                {"_id": "q3", "text": "Weight compression"},
                {"_id": "q4", "text": "Ignored query"},
            ],
        )
        qrels_path = beir_dir / "qrels" / "test.tsv"
        qrels_path.parent.mkdir(parents=True, exist_ok=True)
        qrels_path.write_text(
            "query-id\tcorpus-id\tscore\n"
            "q1\td1\t2\n"
            "q1\td1\t1\n"
            "q1\td3\t1\n"
            "q2\td2\t1\n"
            "q2\td4\t0\n"
            "q3\td4\t1\n"
            "q3\td5\t-1\n"
            "q4\td999\t1\n"
            "q999\td1\t1\n",
            encoding="utf-8",
        )

        beir_out1 = root / "beir_out1.json"
        beir_out2 = root / "beir_out2.json"
        beir_corpus, beir_orphans = convert_corpus(
            beir_dir, beir_out1, "beir", seed=42, max_queries=2, max_docs=3
        )
        convert_corpus(beir_dir, beir_out2, "beir", seed=42, max_queries=2, max_docs=3)
        assert beir_out1.read_text(encoding="utf-8") == beir_out2.read_text(encoding="utf-8")
        reloaded_beir = json.loads(beir_out1.read_text(encoding="utf-8"))
        _validate_corpus_schema(reloaded_beir)
        assert beir_orphans == 3, f"expected 3 orphan qrels, got {beir_orphans}"
        assert len(beir_corpus["queries"]) == 2
        assert len(beir_corpus["documents"]) == 3
        beir_doc_map = {d["id"]: d["text"] for d in reloaded_beir["documents"]}
        if "d1" in beir_doc_map:
            assert beir_doc_map["d1"] == "Vulkan Compute\nShader execution model."
        assert "d3" not in beir_doc_map

        # When max_docs is smaller than the number of required relevant docs, keep all required docs.
        beir_full_q = root / "beir_tight.json"
        tight_corpus, _ = convert_corpus(
            beir_dir, beir_full_q, "beir", seed=7, max_queries=3, max_docs=1
        )
        _validate_corpus_schema(tight_corpus)
        tight_doc_map = {d["id"]: d["text"] for d in tight_corpus["documents"]}
        assert set(tight_doc_map.keys()) == {"d1", "d2", "d4"}
        assert tight_doc_map["d1"] == "Vulkan Compute\nShader execution model."
        assert tight_doc_map["d2"] == "Clustered IVF routing index."

        mteb_dir = root / "mteb_dir"
        _write_jsonl(
            mteb_dir / "corpus.jsonl",
            [
                {"id": "m1", "title": "Hybrid Search", "text": "Combines dense and BM25."},
                {"id": "m2", "text": "Cross-encoder reranking scores pairs."},
                {"id": "m3", "text": "Unrelated distractor document."},
                {"id": "m4", "text": "Another distractor document."},
            ],
        )
        _write_jsonl(
            mteb_dir / "queries.jsonl",
            [
                {"id": "mq1", "query": "dense plus lexical search"},
                {"id": "mq2", "query": "pair reranking"},
            ],
        )
        _write_jsonl(
            mteb_dir / "qrels.jsonl",
            [
                {"query_id": "mq1", "corpus_id": "m1", "score": 1},
                {"query_id": "mq1", "corpus_id": "m2", "score": 0},
                {"query_id": "mq2", "doc_id": "m2", "score": 2},
                {"query_id": "mq2", "doc_id": "missing", "score": 1},
            ],
        )
        mteb_dir_out = root / "mteb_dir_out.json"
        mteb_dir_corpus, mteb_dir_orphans = convert_corpus(
            mteb_dir, mteb_dir_out, "mteb", seed=3, max_queries=2, max_docs=3
        )
        _validate_corpus_schema(json.loads(mteb_dir_out.read_text(encoding="utf-8")))
        assert mteb_dir_orphans == 1
        assert len(mteb_dir_corpus["queries"]) == 2
        assert len(mteb_dir_corpus["documents"]) == 3
        assert {"m1", "m2"}.issubset({d["id"] for d in mteb_dir_corpus["documents"]})

        mteb_subset = root / "mteb_subset.jsonl"
        _write_jsonl(
            mteb_subset,
            [
                {
                    "documents": [
                        {"id": "s1", "text": "First subset document."},
                        {"id": "s2", "text": "   "},
                        {"id": "s3", "text": "Third subset document."},
                    ],
                    "queries": [
                        {"query": "find first", "relevant_ids": ["s1", "s2", "s1"]},
                    ],
                },
                {
                    "documents": [
                        {"id": "s4", "text": "Fourth subset document."},
                        {"id": "s5", "text": "Fifth subset document."},
                    ],
                    "queries": [
                        {"query": "find fourth", "relevant_ids": ["s4"]},
                        {"query": "orphan only", "relevant_ids": ["missing"]},
                    ],
                },
            ],
        )
        mteb_sub_out = root / "mteb_subset_out.json"
        mteb_sub_corpus, mteb_sub_orphans = convert_corpus(
            mteb_subset, mteb_sub_out, "mteb", seed=11, max_queries=2, max_docs=3
        )
        _validate_corpus_schema(json.loads(mteb_sub_out.read_text(encoding="utf-8")))
        assert mteb_sub_orphans == 2
        assert len(mteb_sub_corpus["queries"]) == 2
        assert len(mteb_sub_corpus["documents"]) == 3
        assert {"s1", "s4"}.issubset({d["id"] for d in mteb_sub_corpus["documents"]})

    print("self-test ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert BEIR or MTEB retrieval datasets into EmbedRoute RetrievalCorpus JSON."
    )
    parser.add_argument(
        "--format",
        choices=("beir", "mteb"),
        default="beir",
        help="Input dataset format (beir directory or mteb directory / subset JSONL)",
    )
    parser.add_argument("--input", type=Path, help="Input directory or subset JSONL file")
    parser.add_argument("--output", type=Path, help="Output RetrievalCorpus JSON path")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic subsampling seed")
    parser.add_argument(
        "--max-queries", type=int, default=None, help="Maximum number of queries to keep"
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Maximum documents to keep (all relevant docs for selected queries are always kept)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run inline temp-dir round-trip checks for BEIR and MTEB fixtures",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --self-test is specified")

    try:
        convert_corpus(
            args.input,
            args.output,
            args.format,
            seed=args.seed,
            max_queries=args.max_queries,
            max_docs=args.max_docs,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
