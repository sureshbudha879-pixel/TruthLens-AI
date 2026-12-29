import unittest

from src.validation import (
    validate_review,
    assess_reliability,
    MIN_WORDS,
    MIN_DOMAIN_SIMILARITY,
    MIN_MODEL_SCORE
)


class TestReviewValidation(unittest.TestCase):

    def test_empty_review(self):
        valid, message = validate_review("")
        self.assertFalse(valid)
        self.assertEqual(message, "Please enter a review.")

    def test_whitespace_review(self):
        valid, _ = validate_review("    ")
        self.assertFalse(valid)

    def test_invalid_input_type(self):
        for value in [None, 123, [], {}]:
            with self.subTest(value=value):
                valid, message = validate_review(value)
                self.assertFalse(valid)
                self.assertEqual(
                    message, "Invalid review input."
                )

    def test_nine_words(self):
        review = " ".join(["hotel"] * 9)
        valid, _ = validate_review(review)
        self.assertFalse(valid)

    def test_exactly_ten_words(self):
        self.assertEqual(MIN_WORDS, 10)
        review = " ".join(["hotel"] * 10)
        valid, _ = validate_review(review)
        self.assertTrue(valid)

    def test_valid_hotel_review(self):
        review = (
            "The hotel room was clean and comfortable "
            "and the staff provided excellent service."
        )
        valid, message = validate_review(review)
        self.assertTrue(valid)
        self.assertEqual(message, "Valid input.")

    def test_punctuation_only(self):
        valid, _ = validate_review("!!! ... ???")
        self.assertFalse(valid)


class TestReliabilityGuard(unittest.TestCase):

    def make_result(self, **kwargs):
        result = {
            "max_similarity": 0.85,
            "distilbert_model_score": 0.95,
            "model_agreement": True,
            "assessment": "Deceptive"
        }
        result.update(kwargs)
        return result

    def test_out_of_domain(self):
        result = self.make_result(
            max_similarity=MIN_DOMAIN_SIMILARITY - 0.01
        )
        self.assertEqual(
            assess_reliability(result),
            "Possibly outside supported hotel-review domain"
        )

    def test_domain_similarity_boundary(self):
        self.assertAlmostEqual(MIN_DOMAIN_SIMILARITY, 0.30)
        result = self.make_result(
            max_similarity=MIN_DOMAIN_SIMILARITY
        )
        self.assertEqual(
            assess_reliability(result), "Deceptive"
        )

    def test_model_disagreement(self):
        result = self.make_result(model_agreement=False)
        self.assertEqual(
            assess_reliability(result),
            "Uncertain - models disagree"
        )

    def test_low_model_score(self):
        result = self.make_result(
            distilbert_model_score=MIN_MODEL_SCORE - 0.0001
        )
        self.assertEqual(
            assess_reliability(result),
            "Uncertain - low model score"
        )

    def test_model_score_boundary(self):
        self.assertAlmostEqual(MIN_MODEL_SCORE, 0.65)
        result = self.make_result(
            distilbert_model_score=MIN_MODEL_SCORE
        )
        self.assertEqual(
            assess_reliability(result), "Deceptive"
        )

    def test_truthful_assessment(self):
        result = self.make_result(assessment="Truthful")
        self.assertEqual(
            assess_reliability(result), "Truthful"
        )

    def test_deceptive_assessment(self):
        result = self.make_result(assessment="Deceptive")
        self.assertEqual(
            assess_reliability(result), "Deceptive"
        )

    def test_domain_screening_priority(self):
        result = self.make_result(
            max_similarity=0.10,
            model_agreement=False,
            distilbert_model_score=0.40
        )
        self.assertEqual(
            assess_reliability(result),
            "Possibly outside supported hotel-review domain"
        )

    def test_model_disagreement_priority(self):
        result = self.make_result(
            model_agreement=False,
            distilbert_model_score=0.40
        )
        self.assertEqual(
            assess_reliability(result),
            "Uncertain - models disagree"
        )


if __name__ == "__main__":
    unittest.main()
