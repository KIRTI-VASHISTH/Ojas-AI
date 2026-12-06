
from pathlib import Path
import joblib
import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


class OjasAIEngine:

    def __init__(self, project_root=None):

        self.root = (
            Path(project_root)
            if project_root
            else Path(__file__).resolve().parents[2]
        )

        artifacts = self.root / "artifacts"
        models = self.root / "models"

        # Network classification
        binary_dir = (
            artifacts / "network_classification" / "binary_models"
        )
        multi_dir = (
            artifacts / "network_classification" / "multiclass"
        )

        self.binary_model = joblib.load(
            binary_dir / "xgboost.joblib"
        )

        self.multiclass_model = joblib.load(
            multi_dir / "xgboost.joblib"
        )

        self.label_encoder = joblib.load(
            multi_dir / "label_encoder.joblib"
        )

        self.binary_features = list(
            self.binary_model.feature_names_in_
        )

        # Anomaly detection
        anomaly_dir = artifacts / "network_anomaly_detection"

        self.anomaly_model = joblib.load(
            anomaly_dir / "isolation_forest.joblib"
        )

        self.anomaly_config = joblib.load(
            anomaly_dir / "anomaly_config.joblib"
        )

        self.anomaly_features = self.anomaly_config["feature_columns"]
        self.anomaly_threshold = float(
            self.anomaly_config["threshold"]
        )

        # Vulnerability severity classifier
        self.severity_model = joblib.load(
            models / "vulnerability" / "severity_classifier.joblib"
        )

        # Shared embedding model
        self.embedding_model = SentenceTransformer(
            str(
                models
                / "vulnerability"
                / "retrieval_embedding_model"
            ),
            device="cpu"
        )

        # NVD retrieval
        nvd_dir = (
            artifacts / "vulnerability" / "semantic_retrieval"
        )

        self.nvd_index = faiss.read_index(
            str(nvd_dir / "nvd_faiss.index")
        )

        self.nvd_corpus = pd.read_parquet(
            nvd_dir / "nvd_retrieval_corpus.parquet"
        )

        if self.nvd_index.ntotal != len(self.nvd_corpus):
            raise ValueError("NVD FAISS index and corpus are misaligned")

        # MITRE retrieval
        mitre_dir = artifacts / "threat_intelligence"

        self.mitre_embeddings = np.load(
            mitre_dir / "mitre_technique_embeddings.npy"
        ).astype(np.float32)

        self.mitre_metadata = pd.read_csv(
            mitre_dir / "mitre_embedding_metadata.csv"
        )

        if len(self.mitre_embeddings) != len(self.mitre_metadata):
            raise ValueError("MITRE embeddings and metadata are misaligned")

        if self.mitre_embeddings.shape[1] != 384:
            raise ValueError("Unexpected MITRE embedding dimension")

        print("OJAS-AI ENGINE INITIALIZED")
        print("NVD records:", len(self.nvd_corpus))
        print("MITRE techniques:", len(self.mitre_metadata))

    @staticmethod
    def _prepare_features(data, columns):

        if isinstance(data, dict):
            data = pd.DataFrame([data])

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a DataFrame or dictionary")

        missing = [col for col in columns if col not in data.columns]

        if missing:
            raise ValueError(
                f"Missing {len(missing)} required features: {missing}"
            )

        X = data.loc[:, columns].copy()

        for col in columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

        values = X.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                "Input contains missing or non-finite feature values. "
                "Apply the same cleaning procedure used during training."
            )

        return X

    def predict_network(self, data):

        X = self._prepare_features(
            data, self.binary_features
        )

        binary_pred = self.binary_model.predict(X).astype(int)
        binary_prob = self.binary_model.predict_proba(X)[:, 1]

        multi_pred = self.multiclass_model.predict(X).astype(int)
        multi_labels = self.label_encoder.inverse_transform(
            multi_pred
        )

        results = []

        for i in range(len(X)):

            results.append({
                "binary_prediction": (
                    "ATTACK" if binary_pred[i] == 1 else "BENIGN"
                ),
                "attack_probability": float(binary_prob[i]),
                "multiclass_prediction": str(multi_labels[i])
            })

        return results

    def detect_anomalies(self, data):

        X = self._prepare_features(
            data, self.anomaly_features
        )

        scores = -self.anomaly_model.score_samples(X)

        predictions = (
            scores >= self.anomaly_threshold
        ).astype(int)

        return [
            {
                "anomaly_score": float(scores[i]),
                "is_anomaly": bool(predictions[i]),
                "threshold": self.anomaly_threshold
            }
            for i in range(len(X))
        ]

    def classify_vulnerability(self, description):

        if not isinstance(description, str) or not description.strip():
            raise ValueError("A non-empty vulnerability description is required")

        prediction = self.severity_model.predict([description])[0]

        return {
            "predicted_severity": str(prediction),
            "model": "TF-IDF + LinearSVC"
        }

    def _encode_query(self, query):

        return self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype(np.float32)

    @staticmethod
    def _safe_value(value):

        if isinstance(value, dict):
            return {
                k: OjasAIEngine._safe_value(v)
                for k, v in value.items()
            }

        if isinstance(value, (list, tuple, np.ndarray)):
            return [
                OjasAIEngine._safe_value(v)
                for v in value
            ]

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, pd.Timestamp):
            return value.isoformat()

        if isinstance(value, float) and not np.isfinite(value):
            return None

        return value

    def search_nvd(self, query, top_k=5):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty")

        query_vector = self._encode_query(query)

        scores, indices = self.nvd_index.search(
            query_vector,
            min(top_k, self.nvd_index.ntotal)
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            record = self.nvd_corpus.iloc[int(idx)].to_dict()
            record["similarity"] = float(score)

            results.append(self._safe_value(record))

        return results

    def search_mitre(self, query, top_k=5):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty")

        query_vector = self._encode_query(query)

        scores = (
            self.mitre_embeddings @ query_vector[0]
        )

        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for idx in indices:

            record = self.mitre_metadata.iloc[int(idx)].to_dict()
            record["similarity"] = float(scores[idx])

            results.append(self._safe_value(record))

        return results

    def assess_vulnerability(self, description, top_k=5):

        severity = self.classify_vulnerability(description)

        similar_cves = self.search_nvd(
            description, top_k
        )

        mitre_candidates = self.search_mitre(
            description, top_k
        )

        return {
            "analysis_type": "vulnerability_intelligence",
            "severity_classification": severity,
            "similar_vulnerabilities": similar_cves,
            "candidate_mitre_techniques": mitre_candidates,
            "interpretation": (
                "MITRE results are similarity-based candidates, "
                "not confirmed attack attribution."
            )
        }

    def assess_network(self, data):

        network_results = self.predict_network(data)
        anomaly_results = self.detect_anomalies(data)

        return [
            {
                "analysis_type": "network_security",
                "network_classification": network_results[i],
                "anomaly_detection": anomaly_results[i]
            }
            for i in range(len(network_results))
        ]
