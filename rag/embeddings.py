"""向量编码。可参考 E:/d2lhzq/agent/RAG入门_01_基础实现.ipynb。"""

from functools import lru_cache


MODEL_ID = "BAAI/bge-small-zh-v1.5"
BATCH_SIZE = 16
MAX_INPUT_TOKENS = 512


@lru_cache(maxsize=1)
def load_embedding_model():
    """优先从本地缓存加载 BGE，返回 (tokenizer, encoder)。"""

    from transformers import AutoModel, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        encoder = AutoModel.from_pretrained(
            MODEL_ID, local_files_only=True, use_safetensors=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        encoder = AutoModel.from_pretrained(MODEL_ID, use_safetensors=True)
    return tokenizer, encoder.eval()


def encode_texts(texts: list[str]) -> list[list[float]]:
    """按输入顺序批量编码，返回 [文本数, 向量维数] 的 Python 列表。"""

    if not texts:
        return []

    import torch
    from torch.nn.functional import normalize

    tokenizer, encoder = load_embedding_model()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            inputs = tokenizer(
                batch, padding=True, truncation=True,
                max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            )
            # BGE 用第 0 个 token 的隐状态表示整段文本。
            cls_vectors = encoder(**inputs).last_hidden_state[:, 0, :]
            vectors.extend(normalize(cls_vectors, p=2, dim=1).tolist())
    return vectors


def encode_query(question: str) -> list[float]:
    """用同一个 BGE 模型把单个问题编码为一条向量。"""

    return encode_texts([question])[0]
