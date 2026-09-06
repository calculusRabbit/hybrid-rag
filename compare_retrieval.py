#!/usr/bin/env python3
"""Compare dense and hybrid retrieval on the same fixed development dataset."""
import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path

from core import read_jsonl, write_jsonl, write_json, retrieval_metrics, load_corpus, validate_synthetic, case_id_set, scored_chunks, retrieval_times
from hybrid import build_lexical, lexical_search, fuse
from pipeline import require_compute_node, sha256, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    require_compute_node()
    import faiss
    from sentence_transformers import SentenceTransformer
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / "retrieval.jsonl").exists():
        raise FileExistsError("Comparison output already exists")
    metadata = json.loads((args.base_run / "index_manifest.json").read_text())
    for name, key in (("chunks.jsonl", "metadata_sha256"), ("index.faiss", "index_sha256")):
        if sha256(args.base_run / name) != metadata[key]:
            raise ValueError(f"Checksum mismatch for {name}")
        (args.run / name).symlink_to((args.base_run / name).resolve())
    shutil.copy2(args.base_run / "index_manifest.json", args.run / "index_manifest.json")
    manifest = json.loads((args.base_run / "manifest.json").read_text())
    manifest.update(base_run=str(args.base_run.resolve()),
                    base_slurm_job_id=manifest["slurm_job_id"],
                    slurm_job_id=os.environ["SLURM_JOB_ID"],
                    created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    base_script_sha256=manifest["script_sha256"],
                    script_sha256=sha256(Path(__file__).with_name("pipeline.py")),
                    dataset_type="synthetic_development",
                    dataset_sha256=sha256(args.dataset))
    write_json(args.run / "manifest.json", manifest)
    cases = read_jsonl(args.dataset)
    if sha256(args.corpus) != metadata["corpus_sha256"]:
        raise ValueError("Corpus does not match the base index")
    documents = {}
    for document in load_corpus(args.corpus):
        documents[document["doc_id"]] = document
    if not cases or len(case_id_set(cases)) != len(cases):
        raise ValueError("Cases must be non-empty and unique")
    for case in cases:
        if len(case.get("gold_doc_ids", [])) != 1 or case["gold_doc_ids"][0] not in documents:
            raise ValueError("Invalid source label")
        source = documents[case["gold_doc_ids"][0]]
        validate_synthetic(case, source, source["text"])
    write_jsonl(args.run / "cases.jsonl", cases)
    chunks = read_jsonl(args.run / "chunks.jsonl")
    index = faiss.read_index(str(args.run / "index.faiss"))
    if len(chunks) != index.ntotal:
        raise ValueError("Index count mismatch")
    faiss.omp_set_num_threads(4)
    model = SentenceTransformer(metadata["embedding_model"], device="cuda", local_files_only=True)
    model.max_seq_length = metadata["max_seq_length"]
    if model.get_sentence_embedding_dimension() != index.d:
        raise ValueError("Index dimension mismatch")
    lexical_path = Path(os.environ["TMPDIR"]) / "lexical.sqlite"
    database = build_lexical(chunks, lexical_path)
    log(f"Built lexical index for {len(chunks)} passages")
    dense = []
    hybrid = []
    model.encode(["warm up"], normalize_embeddings=True)
    for case in cases:
        started = time.perf_counter()
        query = model.encode([case["question"]], normalize_embeddings=True)
        scores, ids = index.search(query, min(40, index.ntotal))
        dense_time = time.perf_counter() - started
        dense_ids = []
        for chunk_index in ids[0]:
            if chunk_index >= 0:
                dense_ids.append(int(chunk_index))
        dense.append({"case_id": case["case_id"], "question": case["question"],
                      "retrieval_seconds": dense_time,
                      "retrieved": scored_chunks(chunks, dense_ids[:5], scores[0][:5])})
        ranked = fuse(dense_ids, lexical_search(database, case["question"]), chunks)
        hybrid_results = []
        for chunk_index, score in ranked:
            result = chunks[chunk_index].copy()
            result["score"] = score
            hybrid_results.append(result)
        hybrid.append({"case_id": case["case_id"], "question": case["question"],
                       "retrieval_seconds": time.perf_counter() - started,
                       "retrieved": hybrid_results})
    database.close()
    shutil.copy2(lexical_path, args.run / "lexical.sqlite")
    lexical_path.unlink()
    write_jsonl(args.run / "dense_retrieval.jsonl", dense)
    write_jsonl(args.run / "retrieval.jsonl", hybrid)
    comparison = {"scope": "synthetic development set; not held out; inspect per-case review flags before making accuracy claims",
                  "dataset_sha256": sha256(args.dataset), "cases": len(cases),
                  "dense": retrieval_metrics(cases, dense), "hybrid": retrieval_metrics(cases, hybrid),
                  "method": "MiniLM dense top40 + SQLite FTS5 BM25 top40, RRF k60, max2 passages per source",
                  "script_sha256": sha256(Path(__file__)),
                  "hybrid_module_sha256": sha256(Path(__file__).with_name("hybrid.py"))}
    for name, rows in (("dense", dense), ("hybrid", hybrid)):
        comparison[name]["median_retrieval_seconds"] = statistics.median(retrieval_times(rows))
    write_json(args.run / "comparison.json", comparison)
    log(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
