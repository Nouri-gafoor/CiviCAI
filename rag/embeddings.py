from sentence_transformers import SentenceTransformer
import numpy as np

_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_model = SentenceTransformer(_MODEL_NAME)

def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)

    emb = _model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return emb.astype(np.float32)

def embedding_dim() -> int:
    return _model.get_sentence_embedding_dimension()

def model_name() -> str:
    return _MODEL_NAME
