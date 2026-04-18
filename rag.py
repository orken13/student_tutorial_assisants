"""
rag.py
──────
RAG katmanı: ders içeriklerini embed et, soruya göre ilgili chunk'ı çek.

Stack:
  - Embedding : sentence-transformers (local, free)
  - Vector DB : FAISS (in-memory, fast)
  - Fallback   : keyword search (embedding yoksa)
"""

import json
import pickle
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Document:
    """Vector DB'deki bir belge birimi."""
    doc_id: str
    content: str
    metadata: dict = field(default_factory=dict)  # topic, section, difficulty, vb.
    embedding: Optional[np.ndarray] = None


class RAGPipeline:
    """
    Ders içeriklerini vector DB'e yükle, sorguya göre en alakalı
    chunk'ları getir.

    Kullanım:
        rag = RAGPipeline()
        rag.add_documents(docs)
        results = rag.retrieve("Python'da liste nedir?", top_k=3)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", persist_path: str = None):
        self.model_name = model_name
        self.persist_path = persist_path
        self.documents: List[Document] = []
        self._index = None          # FAISS index
        self._embedder = None       # Sentence transformer model
        self._faiss_available = False
        self._st_available = False
        self._init_backends()

    def _init_backends(self):
        """FAISS ve sentence-transformers'ı yükle, yoksa fallback."""
        try:
            import faiss
            self._faiss_available = True
            print("[RAG] ✅ FAISS yüklendi")
        except ImportError:
            print("[RAG] ⚠️  FAISS yok → keyword search fallback")

        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model_name)
            self._st_available = True
            print(f"[RAG] ✅ Embedder yüklendi: {self.model_name}")
        except (ImportError, OSError, Exception) as e:
            print(f"[RAG] ⚠️  Embedder yüklenemedi ({type(e).__name__}) → keyword search fallback")

    # ──────────────────────────────────────────────────────────
    # Doküman ekleme
    # ──────────────────────────────────────────────────────────

    def add_documents(self, docs: List[Document]):
        """Dökümanları embed edip index'e ekle."""
        if not docs:
            return

        self.documents.extend(docs)

        if self._st_available:
            texts = [d.content for d in docs]
            embeddings = self._embedder.encode(texts, show_progress_bar=False)
            for doc, emb in zip(docs, embeddings):
                doc.embedding = emb.astype(np.float32)
            self._build_faiss_index()
        else:
            # TF-IDF fallback için hazırlık
            self._build_tfidf_index()

        print(f"[RAG] {len(docs)} döküman eklendi. Toplam: {len(self.documents)}")

    def add_text(self, text: str, metadata: dict = None, chunk_size: int = 500, overlap: int = 50):
        """
        Ham metni chunk'lara böl ve ekle.
        Büyük ders dokümanları için kullanılır.
        """
        chunks = self._chunk_text(text, chunk_size, overlap)
        docs = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                doc_id=f"{metadata.get('topic', 'doc')}_{i}",
                content=chunk,
                metadata=metadata or {},
            )
            docs.append(doc)
        self.add_documents(docs)
        return docs

    # ──────────────────────────────────────────────────────────
    # Sorgulama
    # ──────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 3, topic_filter: str = None) -> List[Tuple[Document, float]]:
        """
        Sorguya en alakalı dökümanları döndür.

        Returns:
            [(Document, score), ...] — yüksek score = daha alakalı
        """
        if not self.documents:
            return []

        # Topic filtresi
        candidates = self.documents
        if topic_filter:
            candidates = [d for d in self.documents if d.metadata.get("topic") == topic_filter]
            if not candidates:
                candidates = self.documents  # filtre sonuç vermediyse tümü

        if self._st_available and self._index is not None:
            return self._faiss_retrieve(query, top_k, candidates)
        else:
            return self._keyword_retrieve(query, top_k, candidates)

    def retrieve_context(self, query: str, top_k: int = 3, topic_filter: str = None) -> str:
        """
        Retrieve + sonuçları tek bir string'e birleştir.
        LLM prompt'una eklemek için kullanılır.
        """
        results = self.retrieve(query, top_k, topic_filter)
        if not results:
            return "İlgili içerik bulunamadı."

        parts = []
        for i, (doc, score) in enumerate(results, 1):
            section = doc.metadata.get("section", "")
            header = f"[{i}] {section}" if section else f"[{i}]"
            parts.append(f"{header}\n{doc.content}")

        return "\n\n---\n\n".join(parts)

    # ──────────────────────────────────────────────────────────
    # FAISS index
    # ──────────────────────────────────────────────────────────

    def _build_faiss_index(self):
        if not self._faiss_available:
            return
        import faiss
        embeddings = np.array([d.embedding for d in self.documents if d.embedding is not None])
        if embeddings.shape[0] == 0:
            return
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)  # Inner product = cosine (normalize edilmişse)
        # Normalize
        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)

    def _faiss_retrieve(self, query: str, top_k: int, candidates: List[Document]) -> List[Tuple[Document, float]]:
        import faiss
        q_emb = self._embedder.encode([query]).astype(np.float32)
        faiss.normalize_L2(q_emb)
        scores, indices = self._index.search(q_emb, min(top_k * 2, len(self.documents)))

        results = []
        seen_ids = set()
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if doc.doc_id in seen_ids:
                continue
            if doc not in candidates:
                continue
            seen_ids.add(doc.doc_id)
            results.append((doc, float(score)))
            if len(results) >= top_k:
                break

        return results

    # ──────────────────────────────────────────────────────────
    # Keyword fallback (FAISS yoksa)
    # ──────────────────────────────────────────────────────────

    def _build_tfidf_index(self):
        """Basit TF-IDF skoru için doküman frekansları."""
        pass  # retrieve anında hesaplanır

    def _keyword_retrieve(self, query: str, top_k: int, candidates: List[Document]) -> List[Tuple[Document, float]]:
        """Basit keyword overlap skoru."""
        query_words = set(query.lower().split())
        scored = []
        for doc in candidates:
            doc_words = set(doc.content.lower().split())
            overlap = len(query_words & doc_words)
            if overlap > 0:
                score = overlap / max(len(query_words), 1)
                scored.append((doc, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    # ──────────────────────────────────────────────────────────
    # Yardımcılar
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
        """Metni overlap'li chunk'lara böl."""
        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end == len(words):
                break
            start += chunk_size - overlap
        return chunks

    def save(self, path: str):
        """Index'i diske kaydet."""
        import faiss
        data = {"documents": self.documents}
        with open(f"{path}.pkl", "wb") as f:
            pickle.dump(data, f)
        if self._index is not None:
            faiss.write_index(self._index, f"{path}.faiss")
        print(f"[RAG] Index kaydedildi: {path}")

    def load(self, path: str):
        """Index'i diskten yükle."""
        import faiss
        with open(f"{path}.pkl", "rb") as f:
            data = pickle.load(f)
        self.documents = data["documents"]
        if Path(f"{path}.faiss").exists():
            self._index = faiss.read_index(f"{path}.faiss")
        print(f"[RAG] Index yüklendi: {len(self.documents)} döküman")
