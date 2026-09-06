"""Functions for documents, text chunks, and evaluation data."""

import hashlib
import json
import re
from pathlib import Path


def stable_id(text):
    encoded_text = text.encode("utf-8")
    return hashlib.sha256(encoded_text).hexdigest()[:20]


def clean_space(text):
    return " ".join(text.split())


def split_text(text, size=900, overlap=120):
    if size < 1:
        raise ValueError("Chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be between zero and chunk size")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            search_start = start + size * 2 // 3
            sentence_end = text.rfind(". ", search_start, end)
            word_end = text.rfind(" ", search_start, end)
            boundary = max(sentence_end, word_end)

            if boundary > start + overlap:
                end = boundary + 1

        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append({"text": chunk_text, "start": start, "end": end})

        # A short final chunk must stop here instead of moving backwards.
        if end == len(text):
            break

        start = max(start + 1, end - overlap)

    return chunks


def load_corpus(path):
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Corpus must contain a JSON list")

    documents = []
    seen_text = set()

    for record in records:
        url = str(record.get("url", "")).strip()
        text = clean_space(str(record.get("text", "")))
        if not url or not text:
            continue

        text_id = stable_id(text)
        if text_id in seen_text:
            continue
        seen_text.add(text_id)

        document = {
            "doc_id": stable_id(url + "\n" + text),
            "url": url,
            "title": str(record.get("title", "")),
            "text": text,
        }
        documents.append(document)

    if not documents:
        raise ValueError("Corpus has no documents with text and a URL")

    return documents


def make_chunks(documents, size, overlap):
    chunks = []

    for document in documents:
        text_chunks = split_text(document["text"], size, overlap)

        for text_chunk in text_chunks:
            chunk_key = (
                str(document["doc_id"]) + ":" + str(text_chunk["start"])
                + ":" + str(text_chunk["end"])
            )
            chunk = {
                "chunk_id": stable_id(chunk_key),
                "doc_id": document["doc_id"],
                "title": document["title"],
                "url": document["url"],
                "text": text_chunk["text"],
                "start": text_chunk["start"],
                "end": text_chunk["end"],
            }
            chunks.append(chunk)

    return chunks


def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(value, ensure_ascii=False, indent=2)
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            line = json.dumps(record, ensure_ascii=False)
            file.write(line + "\n")

    temporary_path.replace(path)


def parse_object(text):
    # Accept a JSON object inside a Markdown fence or surrounding explanation.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("Model did not return a JSON object")


def validate_synthetic(value, document, supplied_text):
    required_fields = ["question", "reference_answer", "supporting_quote"]
    for field in required_fields:
        field_value = value.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError("Missing " + field)

    quote = clean_space(value["supporting_quote"])
    if len(quote) < 25 or len(quote) > 700:
        raise ValueError("Evidence must contain 25-700 characters")
    if quote not in clean_space(supplied_text):
        raise ValueError("Evidence quote does not match the source text")

    question = value["question"].strip()
    if len(question) < 15 or len(question) > 400:
        raise ValueError("Invalid question length")

    return {
        "case_id": stable_id(document["doc_id"] + question),
        "question": question,
        "reference_answer": value["reference_answer"].strip(),
        "supporting_quote": quote,
        "gold_doc_ids": [document["doc_id"]],
        "gold_urls": [document["url"]],
        "label_origin": "synthetic_evidence_checked",
        "human_reviewed": False,
        "source_title": document["title"],
    }


def retrieval_metrics(cases, results):
    if not cases:
        raise ValueError("Cannot evaluate an empty dataset")

    results_by_id = {}
    for result in results:
        results_by_id[result["case_id"]] = result

    expected_ids = set()
    for case in cases:
        expected_ids.add(case["case_id"])

    if len(results_by_id) != len(results):
        raise ValueError("Duplicate retrieval results")
    if set(results_by_id) != expected_ids:
        raise ValueError("Retrieval results do not match the evaluation cases")

    hits_at_1 = 0
    hits_at_5 = 0
    evidence_at_5 = 0
    reciprocal_rank_sum = 0.0

    for case in cases:
        documents = results_by_id[case["case_id"]]["retrieved"][:5]
        expected_documents = set(case["gold_doc_ids"])
        first_match = None
        evidence_found = False

        for position, document in enumerate(documents, start=1):
            if first_match is None and document["doc_id"] in expected_documents:
                first_match = position
            if case["supporting_quote"] in clean_space(document["text"]):
                evidence_found = True

        if first_match == 1:
            hits_at_1 += 1
        if first_match is not None:
            hits_at_5 += 1
            reciprocal_rank_sum += 1.0 / first_match
        if evidence_found:
            evidence_at_5 += 1

    total = len(cases)
    return {
        "n": total,
        "source_hit_at_1_count": hits_at_1,
        "source_hit_at_1": hits_at_1 / total,
        "source_hit_at_5_count": hits_at_5,
        "source_hit_at_5": hits_at_5 / total,
        "mrr_at_5": reciprocal_rank_sum / total,
        "exact_evidence_at_5_count": evidence_at_5,
        "exact_evidence_at_5": evidence_at_5 / total,
    }


def validate_grades(value):
    for field in ["correctness", "groundedness", "completeness"]:
        score = value.get(field)
        if type(score) is not int or score not in (0, 1, 2):
            raise ValueError(field + " must be an integer 0, 1, or 2")

    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Judge must provide a reason")

    return {
        "correctness": value["correctness"],
        "groundedness": value["groundedness"],
        "completeness": value["completeness"],
        "reason": reason,
    }


def records_by_id(records):
    results = {}
    for record in records:
        results[record["case_id"]] = record
    return results


def case_id_set(records):
    identifiers = set()
    for record in records:
        identifiers.add(record["case_id"])
    return identifiers


def scored_chunks(chunks, indices, scores):
    results = []
    for index, score in zip(indices, scores):
        if index < 0:
            continue
        result = chunks[int(index)].copy()
        result["score"] = float(score)
        results.append(result)
    return results


def retrieval_times(results):
    times = []
    for result in results:
        times.append(result["retrieval_seconds"])
    return times
