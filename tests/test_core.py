import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import (split_text, make_chunks, load_corpus, parse_object, retrieval_metrics,
                  validate_synthetic, validate_grades, write_jsonl, read_jsonl)


class ChunkingTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(split_text(""), [])

    def test_shorter_than_overlap_terminates(self):
        chunks = split_text("a" * 100)
        texts = []
        for chunk in chunks:
            texts.append(chunk["text"])
        self.assertEqual(texts, ["a" * 100])

    def test_exact_window_no_repeated_tail(self):
        self.assertEqual(len(split_text("a" * 900)), 1)

    def test_small_tail_and_complete_coverage(self):
        for text in ("a" * 1801, "alpha beta. " * 300, "a" * 901, " " * 2000):
            spans = split_text(text)
            for span in spans:
                self.assertEqual(span["text"], text[span["start"]:span["end"]])
                self.assertLessEqual(len(span["text"]), 900)
            if text.strip():
                covered = set()
                for span in spans:
                    covered.update(range(span["start"], span["end"]))
                self.assertEqual(len(covered), len(text))

    def test_invalid_config(self):
        for size, overlap in ((0, 0), (10, 10), (10, -1)):
            with self.assertRaises(ValueError):
                split_text("hello", size, overlap)

    def test_chunk_ids_are_stable_and_distinct(self):
        docs = [{"doc_id": "a", "url": "https://x", "title": "x", "text": "abcdef " * 400}]
        a = make_chunks(docs, 900, 120)
        self.assertEqual(a, make_chunks(docs, 900, 120))
        chunk_ids = set()
        for chunk in a:
            chunk_ids.add(chunk["chunk_id"])
        self.assertEqual(len(a), len(chunk_ids))


class EvaluationTests(unittest.TestCase):
    def test_parse_fenced_json_with_nested_data(self):
        self.assertEqual(parse_object('```json\n{"a":{"b":1}}\n```'), {"a": {"b": 1}})

    def test_invalid_model_output_is_not_a_passing_score(self):
        with self.assertRaises(ValueError):
            parse_object("nothing")
        with self.assertRaises(ValueError):
            validate_grades({"correctness": 4})
        with self.assertRaises(ValueError):
            validate_grades({"correctness": True, "groundedness": 2, "completeness": 2, "reason": "x"})
        with self.assertRaises(ValueError):
            validate_grades({"correctness": 2, "groundedness": 2, "completeness": 2, "reason": ""})

    def test_metrics_distinguish_source_from_evidence(self):
        cases = [{"case_id": "1", "gold_doc_ids": ["a"], "supporting_quote": "actual evidence"},
                 {"case_id": "2", "gold_doc_ids": ["b"], "supporting_quote": "other evidence"}]
        results = [{"case_id": "1", "retrieved": [{"doc_id": "x", "text": "x"},
                    {"doc_id": "a", "text": "wrong passage"}]},
                   {"case_id": "2", "retrieved": [{"doc_id": "b", "text": "other evidence"}]}]
        scores = retrieval_metrics(cases, results)
        self.assertEqual(scores["source_hit_at_1"], .5)
        self.assertEqual(scores["source_hit_at_5"], 1)
        self.assertEqual(scores["exact_evidence_at_5"], .5)
        self.assertEqual(scores["mrr_at_5"], .75)

    def test_missing_result_is_error(self):
        with self.assertRaises(ValueError):
            retrieval_metrics([{"case_id": "x"}], [])

    def test_synthetic_quote_must_exist(self):
        doc = {"doc_id": "1", "url": "https://x", "title": "x"}
        value = {"question": "Where is the testing office?", "reference_answer": "Room 200",
                 "supporting_quote": "The testing office is in room 200."}
        out = validate_synthetic(value, doc, value["supporting_quote"])
        self.assertFalse(out["human_reviewed"])
        with self.assertRaises(ValueError):
            validate_synthetic(value, doc, "A different source")

    def test_corpus_dedup_and_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corpus.json"
            p.write_text(json.dumps([{"url": "a", "text": "hello world"},
                                     {"url": "b", "text": "hello  world"},
                                     {"url": "", "text": "skip"}]))
            docs = load_corpus(p)
            self.assertEqual(len(docs), 1)
            j = Path(tmp) / "out.jsonl"
            write_jsonl(j, docs)
            self.assertEqual(read_jsonl(j), docs)


if __name__ == "__main__":
    unittest.main()
