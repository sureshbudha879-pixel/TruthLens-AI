<!-- TRUTHLENS-PROFESSIONAL-HEADER -->

<div align="center">

# 🛡️ TruthLens AI

### Explainable AI-Powered Review Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-2563EB?style=for-the-badge)

![Version](https://img.shields.io/badge/Version-1.1-blue)
![Verification](https://img.shields.io/badge/Verification%20Checks-37%2F37-success)
![Status](https://img.shields.io/badge/Release-Source%20Code-orange)

**Machine Learning · Deep Learning · NLP · Explainable AI**

</div>

---

## Project Highlights

| Metric | Result |
|---|---:|
| Linear SVM benchmark accuracy | 89.69% |
| DistilBERT benchmark accuracy | 88.44% |
| Indexed hotel reviews | 1,596 |
| Semantic review clusters | 33 |
| Embedding dimensions | 384 |
| Successful verification checks | 37/37 |

Benchmark accuracy does not establish real-world fraud
detection performance. Model predictions are not proof
of deception.

---

> **Repository status: Source-code release**
>
> This repository contains application source code,
> validation tests, and project documentation.
>
> Trained classification models, dataset records,
> FAISS indexes, and dataset-derived artifacts are
> intentionally excluded pending distribution review.
>
> The complete application has been tested locally.
> This repository is not a standalone runnable release
> without the required model and database artifacts.
>
> Public cloud deployment remains pending.



TruthLens AI is an end-to-end AI/ML application designed
to identify potentially deceptive linguistic patterns in
hotel reviews using traditional machine learning,
transformer-based deep learning, semantic similarity
search, and explainable artificial intelligence.

## Problem Statement

Online reviews influence consumer decisions, but misleading
and repetitive reviews can reduce trust in digital platforms.

Traditional classification systems often provide predictions
without sufficient explanations or uncertainty handling.

TruthLens AI addresses these challenges by combining
multiple classification models, semantic retrieval,
feature-level explanations, and reliability screening.

## Key Features

- Linear SVM review classification
- Fine-tuned DistilBERT classification
- Dual-model agreement analysis
- Sentence Transformer text embeddings
- FAISS vector similarity search
- Explainable AI using SVM feature contributions
- Semantic review clustering
- Exact-match and high-similarity detection
- Reliability Guard for uncertain predictions
- Interactive Streamlit dashboard
- CSV export of retrieved reviews
- Model performance analytics

## System Architecture

```mermaid
flowchart TD
    A[User Review] --> B[Input Validation]
    B --> C[Linear SVM]
    B --> D[DistilBERT]
    B --> E[Sentence Transformer]
    E --> F[FAISS Vector Search]
    C --> G[Model Agreement]
    D --> G
    F --> H[Reliability Guard]
    G --> H
    C --> I[Explainable AI]
    H --> J[Streamlit Dashboard]
    I --> J
    F --> J
    J --> K[CSV Export]
```

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Transformer Model | DistilBERT |
| NLP | Hugging Face Transformers |
| Text Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Graph Analysis | NetworkX |
| Web Application | Streamlit |
| Development | Google Colab |

## Dataset

The processed hotel-review benchmark contains:

| Attribute | Count |
|---|---:|
| Total Reviews | 1,596 |
| Deceptive Reviews | 800 |
| Truthful Reviews | 796 |
| Positive Reviews | 800 |
| Negative Reviews | 796 |
| Hotels | 20 |

Dataset provenance and redistribution permissions
must be documented before public data distribution.

## Baseline Model Evaluation

| Model | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| Logistic Regression | 88.28% | 88.27% |
| Linear SVM | 89.14% | 89.13% |
| Naive Bayes | 87.34% | 87.27% |

## Final Model Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Linear SVM | 89.69% | 89.69% |
| DistilBERT | 88.44% | 88.43% |

Linear SVM achieved the highest accuracy on the
project's final benchmark evaluation.

Both models are retained to support complementary
predictions and model agreement analysis.

These results represent benchmark performance,
not independently verified real-world accuracy.

## Semantic Similarity Search

TruthLens AI converts reviews into dense vector
representations using Sentence Transformers.

FAISS retrieves semantically related reviews
from an index containing 1,596 review records.

The project also includes offline semantic
graph analysis identifying 33 review clusters.

The largest identified cluster contains
30 reviews across 16 hotels.

An exact-match retrieval test achieved
a displayed similarity score of 1.000.

Semantic similarity does not independently
establish deception or coordinated activity.

## Explainable AI

The application displays feature-level
contributions from the Linear SVM classifier.

Users can inspect linguistic features that
support truthful or deceptive classifications.

These explanations describe model behavior,
not verified reviewer intent.

## Reliability Guard

The Reliability Guard applies the following
heuristic screening rules:

| Rule | Threshold |
|---|---|
| Minimum review length | 10 words |
| Minimum domain similarity | 0.30 |
| Minimum DistilBERT model score | 0.65 |
| Model agreement | Required for a non-uncertain assessment |

The application can return uncertain assessments
when models disagree or reliability conditions
are not satisfied.

Thresholds are heuristic and require further
validation on independent datasets.

## Project Structure

```text
TruthLens-AI/
├── app.py
├── README.md
├── requirements.txt
├── THIRD_PARTY_NOTICES.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── analysis_engine.py
│   ├── model_downloader.py
│   └── validation.py
├── tests/
│   └── test_validation.py
└── reports/
    ├── automated_testing_report.md
    └── final_testing_report.md
```

Model weights, dataset records, vector indexes and
other restricted artifacts are intentionally excluded.

## Installation and Usage

Development environment: Python 3.13.

### Run validation tests

```bash
python -m unittest discover -s tests -v
```

### Install application dependencies

```bash
pip install -r requirements.txt
```

Clean-environment dependency compatibility has not
yet been verified.

### Required external artifacts

The complete application requires:

- models/svm_pipeline.joblib
- models/label_map.json
- models/distilbert_model/
- vector_database/reviews.index
- vector_database/review_metadata.csv
- vector_database/embedding_model/
- assets/final_model_comparison.csv for model analytics

These artifacts are not included in this source-code
release pending distribution review.

The embedding model supports automatic downloading
from a private Hugging Face repository when an
authorized HF_TOKEN environment variable is available.

Never commit authentication tokens to GitHub.

### Launch the application

After obtaining the required artifacts:

```bash
streamlit run app.py
```

This source-code release is not independently runnable
as a complete application without those artifacts.

## Functional Testing

| Test Case | Status |
|---|---|
| Empty Input Validation | Passed |
| Short Review Validation | Passed |
| Out-of-Domain Screening | Passed |
| Truthful Pattern Assessment | Passed |
| Deceptive Pattern Assessment | Passed |
| Model Disagreement Handling | Passed |
| Low Model Score Boundary Tests | Passed |
| Explainable AI Visualization | Passed |
| Exact-Match Semantic Retrieval | Passed |
| CSV Export | Passed |

The low model score rule was verified through
controlled boundary tests. A corresponding
live model inference example remains unverified.

## Automated Unit Testing

| Metric | Result |
|---|---:|
| Total Tests | 16 |
| Passed | 16 |
| Failed | 0 |
| Pass Rate | 100% |

The automated test suite verifies input validation,
reliability screening, threshold boundaries,
and decision-rule priority.

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Full report: [Automated Testing Report](reports/automated_testing_report.md)

Unit test success does not represent model
classification accuracy.

## Limitations

- Designed primarily for hotel reviews.
- Predictions are not proof of deception.
- Model scores are not calibrated probabilities.
- Semantic similarity does not prove fraud.
- Reliability thresholds require further validation.
- Generalization to other review domains is unverified.

## Future Improvements

- Independent external dataset evaluation
- Model probability calibration
- Improved uncertainty estimation
- Batch review analysis
- Interactive review cluster visualization
- Multilingual review classification
- Extend automatic downloading to remaining authorized artifacts
- Cloud deployment and monitoring

## Developer

**Suresh Budha**

AI/ML Engineering Portfolio Project

## Project Status

Version: 1.1

Core application development and demonstrated
functional testing completed.

Private embedding model hosting and automatic fallback have been verified.

Remaining artifact distribution and public deployment are pending.


## Extended Testing and Model Hosting

TruthLens AI completed 37 successful verification
checks across validation, remote embedding equivalence,
automatic downloading, regression testing, and
integrated remote fallback.

The hosted embedding model produced numerically
equivalent embeddings for all three tested inputs.

Full results and limitations:
[Final Testing Report](reports/final_testing_report.md)

Public deployment and dataset licensing review
remain pending.


<!-- APPLICATION-PREVIEW-START -->

## Application Preview

The following screenshots demonstrate TruthLens AI v1.1
running in its local Streamlit environment.

### Overview Dashboard

System capabilities and benchmark performance.

![Overview Dashboard](screenshots/01_dashboard.png)

### Review Intelligence Analyzer

Interactive review analysis using a synthetic example.

![Review Intelligence Analyzer](screenshots/02_review_analyzer.png)

### AI Assessment and Reliability Guard

Dual-model predictions with uncertainty handling.

![AI Assessment and Reliability Guard](screenshots/03_ai_assessment.png)

### Explainable AI

Positive and negative SVM feature contributions.

![Explainable AI](screenshots/04_explainable_ai.png)

### Semantic Similarity Search

FAISS retrieval results. Dataset text, labels and hotel identifiers are redacted.

![Semantic Similarity Search](screenshots/05_semantic_search.png)

### Model Performance Analytics

Accuracy and Macro F1 comparison of both classifiers.

![Model Performance Analytics](screenshots/06_model_analytics.png)

### About TruthLens AI

Project developer, technology stack and objective.

![About TruthLens AI](screenshots/07_about.png)


> These screenshots demonstrate application functionality,
> not verified real-world fraud detection performance.
> Public deployment remains pending artifact distribution review.

<!-- APPLICATION-PREVIEW-END -->

