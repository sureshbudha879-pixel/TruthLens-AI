
import re

MIN_WORDS = 10
MIN_DOMAIN_SIMILARITY = 0.30
MIN_MODEL_SCORE = 0.65


def validate_review(review):

    if not isinstance(review, str):
        return False, "Invalid review input."

    review = review.strip()

    if not review:
        return False, "Please enter a review."

    words = re.findall(r"\b\w+\b", review)

    if len(words) < MIN_WORDS:
        return False, (
            "Insufficient information. "
            "Please enter at least 10 words."
        )

    return True, "Valid input."


def assess_reliability(result):

    similarity = float(result["max_similarity"])
    model_score = float(result["distilbert_model_score"])

    if similarity < MIN_DOMAIN_SIMILARITY:
        return "Possibly outside supported hotel-review domain"

    if not result["model_agreement"]:
        return "Uncertain - models disagree"

    if model_score < MIN_MODEL_SCORE:
        return "Uncertain - low model score"

    return result["assessment"]
