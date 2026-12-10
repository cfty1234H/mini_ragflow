"""向量检索。给检索测试和问答共用。"""

from math import hypot

from . import embeddings, storage
from .storage import ChunkPreview


class SearchHit(ChunkPreview):
    """一个命中的切片及其余弦相似度。"""

    score: float


def cosine_similarity(query_vector: list[float], chunk_vector: list[float]) -> float:
    """计算两个同维向量的余弦相似度，遇到零向量时返回 0.0。"""

    if len(query_vector) != len(chunk_vector):
        raise ValueError("问题与切片的向量维数不同。更换编码模型后需要重新入库。")

    norm_product = hypot(*query_vector) * hypot(*chunk_vector)
    if norm_product == 0:
        return 0.0
    dot_product = sum(
        query_value * chunk_value
        for query_value, chunk_value in zip(query_vector, chunk_vector)
    )
    return max(-1.0, min(1.0, dot_product / norm_product))


def retrieve(question: str, top_k: int = 3) -> list[SearchHit]:
    """读取候选切片，为每条计算相似度并按降序取前 top_k 条。"""

    question = question.strip()
    if not question:
        raise ValueError("请输入问题。")
    if top_k < 1:
        raise ValueError("top_k 必须是正整数。")

    chunks = storage.list_chunks()
    if not chunks:
        return []

    query_vector = embeddings.encode_query(question)
    hits = []
    for chunk in chunks:
        hits.append(SearchHit(
            id=chunk["id"], doc_id=chunk["doc_id"], source=chunk["source"],
            position=chunk["position"], text=chunk["text"],
            score=cosine_similarity(query_vector, chunk["vector"]),
        ))

    hits.sort(key=lambda hit: hit["score"], reverse=True)
    return hits[:top_k]
