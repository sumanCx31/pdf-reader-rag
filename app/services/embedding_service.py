import gc
from functools import lru_cache
import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME)


def generate_embeddings(texts: list[str], batch_size: int = 8) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_embedding_model()
    all_vectors: list[np.ndarray] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_array = np.asarray(list(model.embed(batch)), dtype=np.float32)
        all_vectors.append(batch_array)
        del batch
        gc.collect()

    embeddings = np.vstack(all_vectors).astype(np.float32, copy=False)
    del all_vectors
    gc.collect()

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, a_min=1e-12, a_max=None)

    return embeddings