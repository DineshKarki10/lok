import unittest

from notes import (
    Page,
    build_note,
    estimate_tokens,
    is_long_note,
    looks_romanized_nepali,
    score_page,
    select_pages,
    should_rewrite_query,
)

NEPALI_PAGE = (
    "नेपालको संविधानमा मौलिक हकहरूको व्यवस्था गरिएको छ। समानताको हक, "
    "स्वतन्त्रताको हक र शिक्षाको हक मौलिक हक हुन्। यी हकहरू संविधानको भाग तीनमा छन्।"
)
ENGLISH_PAGE = (
    "Fundamental rights are listed in Part Three of the Constitution of Nepal. "
    "They include the right to equality, the right to freedom, and the right to education."
)


class EstimateTokensTest(unittest.TestCase):
    def test_empty_text_is_zero(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("   \n "), 0)

    def test_estimate_is_positive_and_devanagari_is_more_expensive(self) -> None:
        nepali = estimate_tokens(NEPALI_PAGE)
        english = estimate_tokens(ENGLISH_PAGE)
        self.assertGreater(nepali, 0)
        self.assertGreater(english, 0)
        # Same-ish length: Devanagari should be estimated higher than Latin.
        self.assertGreater(estimate_tokens("नेपाली" * 20), estimate_tokens("nepali" * 20))


class BuildNoteTest(unittest.TestCase):
    def test_clean_pages_are_kept(self) -> None:
        note = build_note([(1, ENGLISH_PAGE), (2, NEPALI_PAGE)], "test.pdf")
        self.assertEqual(note.page_count, 2)
        self.assertEqual([page.number for page in note.pages], [1, 2])
        self.assertEqual(note.warnings, ())
        self.assertEqual(note.dominant_script, "latin")

    def test_nepali_note_has_devanagari_script(self) -> None:
        note = build_note([(1, NEPALI_PAGE + " " + NEPALI_PAGE)], "ne.pdf")
        self.assertEqual(note.dominant_script, "devanagari")

    def test_scanned_or_empty_page_is_warned_and_left_out(self) -> None:
        note = build_note([(1, ""), (2, ENGLISH_PAGE), (3, "   ") ], "test.pdf")
        self.assertEqual([page.number for page in note.pages], [2])
        self.assertEqual(len(note.warnings), 2)
        self.assertIn("Page 1", note.warnings[0])
        self.assertIn("left out", note.warnings[0])
        self.assertIn("Page 3", note.warnings[1])

    def test_page_with_too_few_letters_is_flagged(self) -> None:
        note = build_note([(1, "12 34 56"), (2, ENGLISH_PAGE)], "test.pdf")
        self.assertEqual([page.number for page in note.pages], [2])
        self.assertIn("Page 1", note.warnings[0])

    def test_preeti_like_gibberish_is_flagged(self) -> None:
        preeti = (
            "g]kfnLsf] ;+j}wflgs gfddf sfo{sf] a'nfO{ k|f]T;flxt u/]sf] 5 . "
            "g]kfnLsf] ;+j}wflgs gfddf sfo{sf] a'nfO{ k|f]T;flxt u/]sf] 5 . "
            "g]kfnLsf] ;+j}wflgs gfddf sfo{sf] a'nfO{ k|f]T;flxt u/]sf] 5 ."
        )
        note = build_note([(1, preeti), (2, ENGLISH_PAGE)], "test.pdf")
        self.assertEqual([page.number for page in note.pages], [2])
        self.assertIn("legacy font", note.warnings[0])

    def test_mojibake_is_flagged(self) -> None:
        mojibake = "à¤¨à¥‡à¤ªà¤¾à¤²à¤•à¥‹ à¤¸à¤‚à¤µà¤¿à¤§à¤¾à¤¨ " * 8
        note = build_note([(1, mojibake)], "test.pdf")
        self.assertEqual(note.pages, ())
        self.assertTrue(note.warnings)
        self.assertIn("garbled", note.warnings[0])

    def test_all_bad_pages_gives_empty_note(self) -> None:
        note = build_note([(1, ""), (2, "hi")], "test.pdf")
        self.assertEqual(note.pages, ())
        self.assertEqual(note.total_tokens, 0)
        self.assertEqual(len(note.warnings), 2)


class PageSelectionTest(unittest.TestCase):
    def _short_note(self):
        return build_note([(1, ENGLISH_PAGE), (2, NEPALI_PAGE)], "short.pdf")

    def _long_note(self):
        filler = (
            "Public administration is an important subject for Loksewa and Banking exams. "
            "This page gives general background information about office management. "
        )
        raw_pages = []
        for number in range(1, 9):
            body = filler * 40
            if number == 5:
                body += (
                    " Federalism in Nepal shares power between the federal parliament, "
                    "provincial assemblies and local governments. Federalism parliament "
                    "provinces are key terms. " * 4
                )
            raw_pages.append((number, body))
        note = build_note(raw_pages, "long.pdf")
        self.assertTrue(is_long_note(note))
        return note

    def test_short_note_returns_all_pages_in_order(self) -> None:
        note = self._short_note()
        self.assertFalse(is_long_note(note))
        selected = select_pages(note, "anything")
        self.assertEqual([page.number for page in selected], [1, 2])

    def test_long_note_selects_relevant_page_within_budget(self) -> None:
        note = self._long_note()
        selected = select_pages(note, "What does federalism say about parliament and provinces?")
        numbers = [page.number for page in selected]
        self.assertIn(5, numbers)
        self.assertLess(len(selected), len(note.pages))
        self.assertEqual(numbers, sorted(numbers))
        selected_tokens = sum(estimate_tokens(page.text) for page in selected)
        self.assertLessEqual(selected_tokens, 3200 + 50)

    def test_long_note_unmatched_query_falls_back_to_first_page(self) -> None:
        note = self._long_note()
        selected = select_pages(note, "zzzz qqqq xxxx")
        self.assertEqual([page.number for page in selected], [1])

    def test_nepali_suffix_matching(self) -> None:
        note = build_note([(1, NEPALI_PAGE)], "ne.pdf")
        query = "मौलिक हकहरूको बारेमा बताउनुहोस्"
        self.assertGreater(score_page(query, NEPALI_PAGE), 0.0)
        self.assertGreater(len(select_pages(note, query)), 0)

    def test_select_pages_handles_empty_note(self) -> None:
        note = build_note([(1, "")], "empty.pdf")
        self.assertEqual(select_pages(note, "anything"), [])


class QueryRewriteTest(unittest.TestCase):
    def _long_note(self, page_text: str, dominant: str):
        pages = [(number, (page_text + " ") * 24) for number in range(1, 12)]
        note = build_note(pages, "long.pdf")
        self.assertTrue(is_long_note(note))
        self.assertEqual(note.dominant_script, dominant)
        return note

    def test_short_note_never_rewrites(self) -> None:
        short = build_note([(1, NEPALI_PAGE)], "short.pdf")
        self.assertFalse(should_rewrite_query("kasari huncha?", is_follow_up=True, note=short))

    def test_long_devanagari_note_rewrites_romanized_english_and_followups(self) -> None:
        long_ne = self._long_note(NEPALI_PAGE, "devanagari")
        self.assertTrue(should_rewrite_query("samvidhan ma muluk hakk", is_follow_up=False, note=long_ne))
        # Cross-script lookup for an English first question on a Devanagari note.
        self.assertTrue(should_rewrite_query("What are fundamental rights?", is_follow_up=False, note=long_ne))
        # Follow-ups are rewritten even if they happen to be in Devanagari? No: Devanagari is already searchable.
        self.assertFalse(should_rewrite_query("यसको अर्थ के हो?", is_follow_up=True, note=long_ne))
        self.assertTrue(should_rewrite_query("Explain it again", is_follow_up=True, note=long_ne))

    def test_long_latin_note_keeps_english_first_question(self) -> None:
        long_en = self._long_note(ENGLISH_PAGE, "latin")
        self.assertFalse(should_rewrite_query("What is federalism?", is_follow_up=False, note=long_en))
        self.assertTrue(should_rewrite_query("Explain that in simple words", is_follow_up=True, note=long_en))
        self.assertTrue(should_rewrite_query("kasari huncha yo", is_follow_up=False, note=long_en))

    def test_looks_romanized_nepali(self) -> None:
        self.assertTrue(looks_romanized_nepali("samvidhan k ho?"))
        self.assertTrue(looks_romanized_nepali("ma bujhena, feri bhane"))
        self.assertFalse(looks_romanized_nepali("What is federalism?"))
        self.assertFalse(looks_romanized_nepali("नेपालको संविधान"))


if __name__ == "__main__":
    unittest.main()
