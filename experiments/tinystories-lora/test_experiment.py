import unittest

from experiment import opening


class OpeningTest(unittest.TestCase):
    def test_counts_an_opening_after_whitespace(self):
        self.assertEqual(opening(chr(10) + "Once upon a time, there was a fox."), "once")
        self.assertEqual(opening(" Long, long ago, there was a fox."), "long")

    def test_phrase_must_start_the_text_and_end_on_a_word_boundary(self):
        self.assertEqual(opening("Then, once upon a time, a fox appeared."), "other")
        self.assertEqual(opening("Once upon a timetable"), "other")


if __name__ == "__main__":
    unittest.main()
