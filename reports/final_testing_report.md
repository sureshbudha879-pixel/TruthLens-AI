# TruthLens AI v1.1 — Final Testing Report

## 1. Project Overview

TruthLens AI is an explainable hotel-review analysis
system combining classical machine learning, transformer
classification, and semantic similarity retrieval.

## 2. Testing Summary

| Testing Category | Checks | Passed | Failed |
|---|---:|---:|---:|
| Automated validation | 16 | 16 | 0 |
| Remote embedding equivalence | 3 | 3 | 0 |
| Automatic downloader | 5 | 5 | 0 |
| End-to-end regression | 8 | 8 | 0 |
| Integrated remote fallback | 5 | 5 | 0 |
| Total | 37 | 37 | 0 |

Observed pass rate: 100%

These are combined unit, integration, and numerical
verification checks, not 37 independent unit tests.

## 3. Model Evaluation

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Linear SVM | 89.6875% | 89.6866% |
| DistilBERT | 88.4375% | 88.4320% |

These are previously recorded benchmark results,
not accuracy measurements from the integration tests.

## 4. Automatic Downloader Tests

- TC-17: Local model loading — PASS
- TC-18: Remote model download — PASS
- TC-19: Missing token handling — PASS
- TC-20: Required artifact files — PASS
- TC-21: Downloaded model inference — PASS

## 5. Regression Tests

- TC-22: Engine initialization — PASS
- TC-23: Local-first loading — PASS
- TC-24: SVM classification — PASS
- TC-25: DistilBERT classification — PASS
- TC-26: Semantic similarity — PASS
- TC-27: Explainable AI — PASS
- TC-28: Complete review analysis — PASS
- TC-29: Vector database consistency — PASS

## 6. Integrated Remote Fallback Tests

- TC-30: Local embedding absent — PASS
- TC-31: Automatic remote download — PASS
- TC-32: Classification consistency — PASS
- TC-33: Similarity consistency — PASS
- TC-34: Assessment consistency — PASS

## 7. Remote Embedding Verification

Embedding model: all-MiniLM-L6-v2

Embedding dimensions: 384

Test inputs: 3

Cosine similarities:
- Review 1: 1.00000000
- Review 2: 1.00000000
- Review 3: 1.00000000

Maximum absolute difference: 0.0

Numerical equivalence: PASS

## 8. Integrated Local vs Remote Results

| Parameter | Local | Remote |
|---|---|---|
| SVM prediction | truthful | truthful |
| DistilBERT prediction | deceptive | deceptive |
| DistilBERT score | 0.5442990064620972 | 0.5442990064620972 |
| Maximum similarity | 0.8118770718574524 | 0.8118770718574524 |
| Assessment | Uncertain | Uncertain |

## 9. Vector Database

- Indexed reviews: 1,596
- Embedding dimensions: 384
- Hotels: 20
- Semantic clusters: 33
- Similarity search: FAISS

## 10. Security and Reliability

- Hugging Face repository remains private.
- Authentication token is stored in Colab Secrets.
- Missing-token error handling verified.
- Local-first model loading verified.
- Downloaded model cache excluded from Git.
- Integration source backups preserved.
- Model predictions are not proof of review fraud.

## 11. Limitations and Pending Work

- Original dataset licensing remains unverified.
- Public redistribution of dataset-derived artifacts
  remains pending review.
- Fine-tuned DistilBERT and SVM hosting is pending.
- Remote fallback testing covered the embedding model.
- Required-file checks are not cryptographic verification.
- Clean-environment dependency installation is pending.
- Full public Streamlit deployment is pending.
- Integration checks do not establish real-world
  classification accuracy or probability calibration.
- Manual low-score agreement testing was not observed
  with a live sample; controlled validation tests passed.

## 12. Current Status

Local application: FUNCTIONALLY VERIFIED

Embedding model hosting: VERIFIED

Automatic embedding model downloading: VERIFIED

Integrated remote fallback: VERIFIED

Public deployment: PENDING


Report generated: 2026-12-29 20:26:38
