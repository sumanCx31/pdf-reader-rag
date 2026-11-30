from functools import lru_cache
import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME)


def generate_embeddings(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = get_embedding_model()
    vectors = list(model.embed(texts))
    embeddings = np.asarray(vectors, dtype=np.float32)

    # L2-normalize rows to match normalize_embeddings=True for cosine/IP search
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, a_min=1e-12, a_max=None)

    return embeddings