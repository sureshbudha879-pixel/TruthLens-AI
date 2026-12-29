# TruthLens AI v1.1 - Automated Testing Report

## Test Summary

- Framework: Python unittest
- Total tests: 16
- Passed: 16
- Failed: 0
- Pass rate: 100%
- Execution time: 0.002 seconds
- Exit code: 0
- Status: PASS
- Generated: 2026-12-29T19:54:40

## Test Coverage

- Input type validation
- Empty and whitespace input handling
- Minimum word count validation
- Punctuation-only input handling
- Domain similarity screening
- Model disagreement handling
- Low model score screening
- Threshold boundary testing
- Reliability rule priority
- Truthful and deceptive assessment handling

## Reproduction

Run from the application directory:

```bash
python -m unittest discover -s tests -v
```

## Complete Test Output

```text
test_deceptive_assessment (test_validation.TestReliabilityGuard.test_deceptive_assessment) ... ok
test_domain_screening_priority (test_validation.TestReliabilityGuard.test_domain_screening_priority) ... ok
test_domain_similarity_boundary (test_validation.TestReliabilityGuard.test_domain_similarity_boundary) ... ok
test_low_model_score (test_validation.TestReliabilityGuard.test_low_model_score) ... ok
test_model_disagreement (test_validation.TestReliabilityGuard.test_model_disagreement) ... ok
test_model_disagreement_priority (test_validation.TestReliabilityGuard.test_model_disagreement_priority) ... ok
test_model_score_boundary (test_validation.TestReliabilityGuard.test_model_score_boundary) ... ok
test_out_of_domain (test_validation.TestReliabilityGuard.test_out_of_domain) ... ok
test_truthful_assessment (test_validation.TestReliabilityGuard.test_truthful_assessment) ... ok
test_empty_review (test_validation.TestReviewValidation.test_empty_review) ... ok
test_exactly_ten_words (test_validation.TestReviewValidation.test_exactly_ten_words) ... ok
test_invalid_input_type (test_validation.TestReviewValidation.test_invalid_input_type) ... ok
test_nine_words (test_validation.TestReviewValidation.test_nine_words) ... ok
test_punctuation_only (test_validation.TestReviewValidation.test_punctuation_only) ... ok
test_valid_hotel_review (test_validation.TestReviewValidation.test_valid_hotel_review) ... ok
test_whitespace_review (test_validation.TestReviewValidation.test_whitespace_review) ... ok

----------------------------------------------------------------------
Ran 16 tests in 0.002s

OK

```

## Scope and Limitations

These tests verify the input validation module
and Reliability Guard decision logic.

They do not independently validate model accuracy,
probability calibration, inference performance,
or production deployment reliability.
