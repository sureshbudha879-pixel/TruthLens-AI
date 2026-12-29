
import json
import joblib
import faiss
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from .model_downloader import ensure_embedding_model


class TruthLensEngine:

    def __init__(self, app_path=None, hf_token=None):

        self.root = (
            Path(app_path)
            if app_path
            else Path(__file__).resolve().parents[1]
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        models = self.root / "models"
        vectors = self.root / "vector_database"

        with open(models / "label_map.json") as f:
            self.label_map = {
                int(k): v
                for k, v in json.load(f).items()
            }

        self.svm = joblib.load(
            models / "svm_pipeline.joblib"
        )

        self.vectorizer = self.svm[:-1]
        self.classifier = self.svm.steps[-1][1]

        self.feature_names = (
            self.vectorizer.get_feature_names_out()
        )

        self.coefficients = self.classifier.coef_[0]

        bert_path = models / "distilbert_model"

        self.tokenizer = AutoTokenizer.from_pretrained(
            bert_path
        )

        self.bert = (
            AutoModelForSequenceClassification
            .from_pretrained(bert_path)
            .to(self.device)
        )

        self.bert.eval()

        embedding_path = ensure_embedding_model(
            token=hf_token,
            app_dir=self.root
        )

        self.embedding_model = SentenceTransformer(
            str(embedding_path),
            device=str(self.device)
        )

        self.index = faiss.read_index(
            str(vectors / "reviews.index")
        )

        self.metadata = pd.read_csv(
            vectors / "review_metadata.csv"
        )

        assert self.index.ntotal == len(self.metadata)
        assert self.index.ntotal > 0

    def validate_review(self, review):

        if not isinstance(review, str) or not review.strip():
            raise ValueError("Please enter a valid review.")

        return review.strip()

    def explain_review(self, review, top_n=10):

        review = self.validate_review(review)

        values = self.vectorizer.transform(
            [review]
        ).toarray()[0]

        contributions = values * self.coefficients

        explanation = pd.DataFrame({
            "feature": self.feature_names,
            "tfidf": values,
            "coefficient": self.coefficients,
            "contribution": contributions
        })

        explanation = explanation[
            explanation["tfidf"] != 0
        ].copy()

        explanation["importance"] = (
            explanation["contribution"].abs()
        )

        explanation["supports_class"] = np.where(
            explanation["contribution"] > 0,
            self.label_map[int(self.classifier.classes_[1])],
            self.label_map[int(self.classifier.classes_[0])]
        )

        explanation = explanation.sort_values(
            "importance",
            ascending=False
        )

        prediction = int(
            self.svm.predict([review])[0]
        )

        score = float(
            self.svm.decision_function([review])[0]
        )

        reconstructed = (
            contributions.sum()
            + self.classifier.intercept_[0]
        )

        assert np.isclose(score, reconstructed)

        return {
            "prediction": self.label_map[prediction],
            "decision_score": score,
            "explanation": explanation.head(top_n)
        }

    def predict_distilbert(self, review):

        review = self.validate_review(review)

        inputs = self.tokenizer(
            review,
            return_tensors="pt",
            truncation=True,
            max_length=256
        ).to(self.device)

        with torch.inference_mode():

            outputs = self.bert(**inputs)

            scores = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        prediction = int(scores.argmax().item())

        return {
            "prediction": self.label_map[prediction],
            "model_score": float(scores[prediction].item())
        }

    def search_similar_reviews(self, review, top_k=5):

        review = self.validate_review(review)

        embedding = self.embedding_model.encode(
            [review],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        embedding = np.ascontiguousarray(
            embedding,
            dtype=np.float32
        )

        top_k = min(
            max(int(top_k), 1),
            self.index.ntotal
        )

        scores, indices = self.index.search(
            embedding,
            top_k
        )

        valid = indices[0] >= 0

        results = self.metadata.iloc[
            indices[0][valid]
        ][
            ["review", "label", "sentiment", "hotel"]
        ].copy()

        results.insert(
            0,
            "similarity",
            scores[0][valid]
        )

        return results.reset_index(drop=True)

    def analyze_review(self, review, top_k=5):

        review = self.validate_review(review)

        svm = self.explain_review(review)
        bert = self.predict_distilbert(review)

        matches = self.search_similar_reviews(
            review,
            top_k
        )

        agreement = (
            svm["prediction"] == bert["prediction"]
        )

        max_similarity = float(
            matches["similarity"].max()
        )

        if not agreement:
            assessment = "Uncertain - models disagree"

        elif svm["prediction"] == "deceptive":
            assessment = "Deceptive linguistic pattern"

        else:
            assessment = "Truthful linguistic pattern"

        similarity_flag = (
            "High semantic similarity"
            if max_similarity >= 0.85
            else "No high-similarity match"
        )

        return {
            "review": review,
            "svm_prediction": svm["prediction"],
            "svm_decision_score": svm["decision_score"],
            "distilbert_prediction": bert["prediction"],
            "distilbert_model_score": bert["model_score"],
            "model_agreement": agreement,
            "assessment": assessment,
            "max_similarity": max_similarity,
            "similarity_flag": similarity_flag,
            "similar_reviews": matches,
            "explanation": svm["explanation"]
        }
