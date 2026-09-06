# Recorded evaluation

Evaluation recorded December 6, 2026. The corpus contains 13,297 unique documents,
split into 99,652 chunks. The fixed development dataset contains 30 synthetic
questions with source IDs, reference answers, and literal evidence quotes.

| Measure | Dense | Hybrid |
| --- | ---: | ---: |
| Expected-source Hit@1 | 9/30 | 13/30 |
| Expected-source Hit@5 | 17/30 | 25/30 |
| MRR@5 | 0.409 | 0.593 |
| Literal evidence in top five chunks | 13/30 | 21/30 |
| Median warmed retrieval | 5.6 ms | 16.9 ms |

Hybrid retrieval uses dense top-40 and BM25 top-40, reciprocal-rank fusion with
k=60, and at most two passages from one source. Both methods use the same corpus,
dense index, questions, and labels. Increased retrieval time is the tradeoff for
the additional lexical search. Timings exclude model startup and answer generation.

The answer model is Qwen2.5-7B-Instruct. Llama-3.1-8B-Instruct grades answers on a
0-2 scale for correctness, groundedness, and completeness. Full-score counts were
18/30, 26/30, and 20/30 respectively. All 30 final judge outputs passed schema
validation. These counts are model judgments, not verified answer accuracy.

The questions were generated with Llama, mechanically checked for literal evidence,
and reviewed with AI assistance. Eleven examples were corrected for ambiguity,
references, evidence, or temporal context. No source documents were removed based
on retrieval performance. This is a development set; there is no held-out claim.

Raw aggregate data: [comparison.json](comparison.json), [metrics.json](metrics.json).
Per-case data: [review.jsonl](review.jsonl). Dataset changes are recorded in
[review_audit.json](../evaluation_sets/review_audit.json).

During cleanup, code is checked against the original document/chunk output,
ranking behavior, and model prompts. Runtime manifests save source hashes so a
recorded run can be distinguished from later source changes. The full corpus and
large index files are not included in Git.

The cleaned code passed an end-to-end SLURM run with the same retrieval and answer-grade counts. All five core source checksums are recorded in [verification.json](verification.json).
