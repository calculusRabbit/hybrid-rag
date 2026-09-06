import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybrid import build_lexical, lexical_search, lexical_query, fuse


class HybridTests(unittest.TestCase):
    def test_lexical_recovers_specific_name_missing_from_dense_results(self):
        chunks = [{"doc_id": "a", "title": "News", "text": "A student attended college."},
                  {"doc_id": "b", "title": "Returning student", "text": "Renee Fritts attended Butler Community College."}]
        with tempfile.TemporaryDirectory() as tmp:
            db = build_lexical(chunks, Path(tmp) / "fts.db")
            self.assertEqual(lexical_search(db, "Where did Renee Fritts attend college?")[0], 1)
            db.close()

    def test_query_is_escaped_and_empty_is_safe(self):
        self.assertEqual(lexical_query('what is the AND OR "'), "")
        self.assertIn('"nursing"', lexical_query('Nursing -- NOT title:foo'))

    def test_fusion_rewards_agreement_and_limits_duplicate_documents(self):
        chunks = [{"doc_id": "a"}, {"doc_id": "b"}, {"doc_id": "b"}, {"doc_id": "b"}, {"doc_id": "c"}]
        out = fuse([0, 1, 2, 3, 4], [1, 2, 3, 4, 0], chunks)
        self.assertEqual(out[0][0], 1)
        document_count = 0
        selected_ids = set()
        for chunk_index, score in out:
            selected_ids.add(chunk_index)
            if chunks[chunk_index]["doc_id"] == "b":
                document_count += 1
        self.assertLessEqual(document_count, 2)
        self.assertEqual(len(selected_ids), len(out))


if __name__ == "__main__":
    unittest.main()
