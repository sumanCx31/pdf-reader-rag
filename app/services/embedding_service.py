
from sentence_transformers import SentenceTransformer
from functools import lru_cache


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def get_embedding_model():

    model = SentenceTransformer(MODEL_NAME)

    return model


def generate_embeddings(texts: list[str]):

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embeddings
