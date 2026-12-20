import unittest
from src.normalizer import TextNormalizer

N = TextNormalizer()

class TestNormalizer(unittest.TestCase):
    def test_clean_plates_unchanged(self):
        for p in ["MH12AB1234", "DL8CAF5030", "KA011234", "22BH1234AA"]:
            self.assertEqual(N.normalize(p), p)

    def test_punctuation_and_case(self):
        self.assertEqual(N.normalize("mh 12-ab 1234"), "MH12AB1234")

    def test_position_aware_repairs(self):
        self.assertEqual(N.normalize("MHI2AB1Z34"), "MH12AB1234")   # I->1, Z->2 in digit slots
        self.assertEqual(N.normalize("MH12A81234"), "MH12AB1234")   # 8->B in series slot
        self.assertEqual(N.normalize("0L8CAF5O30"), "DL8CAF5030")   # 0->D only where it makes a real state
        self.assertEqual(N.normalize("22BH1Z34AA"), "22BH1234AA")

    def test_garbage_left_alone(self):
        self.assertEqual(N.normalize("HELLO"), "HELLO")
        self.assertFalse(N.is_valid(N.normalize("HELLO")))

if __name__ == "__main__":
    unittest.main()
