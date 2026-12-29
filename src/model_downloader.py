import os
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "SureshBudha/TruthLens-AI-Models"

APP_DIR = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json"
]


def model_available(model_dir):
    return all(
        (model_dir / file).is_file()
        for file in REQUIRED_FILES
    )


def ensure_embedding_model(token=None, app_dir=None):

    root = Path(app_dir) if app_dir is not None else APP_DIR

    model_dir = root / "vector_database" / "embedding_model"

    if model_available(model_dir):
        return model_dir

    token = token or os.getenv("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to download the private model."
        )

    cache_dir = root / ".model_cache"

    snapshot_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        token=token,
        allow_patterns=["embedding_model/*"],
        cache_dir=str(cache_dir)
    )

    downloaded_model = Path(snapshot_path) / "embedding_model"

    if not model_available(downloaded_model):
        raise RuntimeError(
            "Downloaded embedding model is incomplete."
        )

    return downloaded_model
