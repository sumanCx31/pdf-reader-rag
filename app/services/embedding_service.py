import gc
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 1


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    print("Loading embedding model...")

    model = TextEmbedding(model_name=MODEL_NAME)

    print("Embedding model loaded successfully.")

    return model


def generate_embeddings(texts: list[str]) -> np.ndarray:

    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_embedding_model()

    embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        batch_embeddings = list(model.embed(batch))

        batch_array = np.asarray(
            batch_embeddings,
            dtype=np.float32
        )

        embeddings.append(batch_array)

        del batch_embeddings
        del batch_array
        del batch

        gc.collect()

    result = np.vstack(embeddings).astype(
        np.float32,
        copy=False
    )

    del embeddings
    gc.collect()

    # Normalize embeddings for cosine similarity
    norms = np.linalg.norm(
        result,
        axis=1,
        keepdims=True
    )

    result = result / np.clip(
        norms,
        a_min=1e-12,
        a_max=None
    )

    return result