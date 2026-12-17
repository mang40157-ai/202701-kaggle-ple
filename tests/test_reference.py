"""Reference table and citation comparison tests."""

import unittest

from ple_agent import reference


class CitationTest(unittest.TestCase):
    def test_known_cover_value_matches(self):
        status = reference.citation_status("ACI 318-19", "20.5.1.3", 20, "mm")
        self.assertEqual(status["status"], "match")

    def test_cover_value_in_inches_is_compared_after_conversion(self):
        status = reference.citation_status("ACI 318", "Table 20.5.1.3", 1.575, "in")
        self.assertEqual(status["status"], "match")  # 1.575 in = 40.005 mm

    def test_close_but_wrong_cover_value_is_a_mismatch(self):
        status = reference.citation_status("ACI 318", "Table 20.5.1.3", 1.5, "in")
        self.assertEqual(status["status"], "mismatch")  # 1.5 in = 38.1 mm
    def test_wrong_value_is_a_mismatch(self):
        status = reference.citation_status("ACI 318", "20.5.1.3", 30, "mm")
        self.assertEqual(status["status"], "mismatch")
        self.assertEqual(status["table_value"], 20)

    def test_unknown_clause_is_unverified(self):
        status = reference.citation_status("ACI 318", "99.99.99", 1, "mm")
        self.assertEqual(status["status"], "unverified")

    def test_unknown_standard_is_unverified(self):
        status = reference.citation_status("XYZ 1", "1.1", None, None)
        self.assertEqual(status["status"], "unverified")

    def test_live_load_alternate_unit(self):
        status = reference.citation_status("ASCE 7-22", "Table 4.3-1", 40, "psf")
        self.assertEqual(status["status"], "match")

    def test_search_ranks_the_right_entry(self):
        hits = reference.search("office uniform live load")
        self.assertTrue(hits)
        self.assertIn("office", hits[0]["quantity"])

    def test_find_by_standard_only(self):
        hits = reference.find("NEC 2023", "210.20(A)")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["value"], 125)

    def test_text_search_reports_file_and_line(self):
        text = "line one\nMinimum cover is 40 mm in this case.\nline three"
        hits = reference.search_text(text, "minimum cover", path="spec.txt")
        self.assertEqual(hits[0]["line"], 2)
        self.assertEqual(hits[0]["path"], "spec.txt")


if __name__ == "__main__":
    unittest.main()
