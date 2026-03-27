from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import uuid
from config import QDRANT_URL, QDRANT_COLLECTION_NAME, QDRANT_SEARCH_LIMIT

client = QdrantClient(url=QDRANT_URL)

def init_db(vector_size: int):
    """Initialize Qdrant collection if it doesn't already exist."""
    collections = client.get_collections().collections
    if not any(c.name == QDRANT_COLLECTION_NAME for c in collections):
        client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

def store_chunks(chunks: list[str], embeddings: list[list[float]], source_name: str):
    """Store text chunks and their corresponding embeddings into the Qdrant DB."""
    if not chunks: return
    
    init_db(len(embeddings[0]))
    
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb,
            payload={"text": chunk, "source": source_name}
        )
        for chunk, emb in zip(chunks, embeddings)
    ]
    client.upsert(
        collection_name=QDRANT_COLLECTION_NAME,
        points=points
    )

def search_chunks(query_embedding: list[float], limit: int = QDRANT_SEARCH_LIMIT):
    """Search for the most similar text chunks based on the query embedding."""
    init_db(len(query_embedding))
    search_result = client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=query_embedding,
        limit=limit
    ).points
    return [hit.payload["text"] for hit in search_result]
