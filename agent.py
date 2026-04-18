"""
agent.py
────────
Orchestrator: RAG + StateMachine + Memory'i bir araya getirir.

Ollama stack (senin kurulumun):
  - Router  : mistral   → soruyu sınıflandır, akışı yönet
  - Executor: llama3    → cevap üret, ders anlat

Flow:
    1. teach()     → TEACHING state, chunk chunk anlat
    2. interrupt() → state'i dondur, Q&A'ye geç
    3. answer()    → RAG + memory ile cevap üret
    4. resume()    → kaldığı yerden devam
"""

import asyncio
import json
import time
from typing import AsyncIterator, Optional
import httpx

from state_machine import StateMachine, TutorState, TeachingContext, ContentChunk
from rag import RAGPipeline, Document
from memory import ShortTermMemory, LongTermMemory


# ══════════════════════════════════════════════════════════════
# Ollama istemcisi
# ══════════════════════════════════════════════════════════════

class OllamaClient:
    """Ollama HTTP API'si ile konuşur."""

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    async def chat(self, model: str, messages: list, stream: bool = False) -> str:
        """
        Tek seferlik chat. Stream değilse tüm cevabı döner.
        """
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/api/chat",
                json={"model": model, "messages": messages, "stream": False}
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]

    async def stream_chat(self, model: str, messages: list) -> AsyncIterator[str]:
        """
        Streaming chat — token token yield eder.
        Real-time UI için kullanılır (WebSocket).
        """
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={"model": model, "messages": messages, "stream": True}
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            token = data.get("message", {}).get("content", "")
                            if token:
                                yield token
                            if data.get("done"):
                                break
                        except json.JSONDecodeError:
                            pass


# ══════════════════════════════════════════════════════════════
# Router Agent (Mistral)
# ══════════════════════════════════════════════════════════════

class RouterAgent:
    """
    Gelen mesajı sınıflandırır:
      - INTERRUPT     → öğrenci ders sırasında soru sordu
      - ON_TOPIC      → soru dersle ilgili
      - OFF_TOPIC     → soru dersle alakasız
      - CLARIFICATION → "ne demek istediğini anlamadım" gibi
      - COMMAND       → "dur", "devam et", "tekrar anlat" gibi komutlar
    """

    ROUTER_PROMPT = """Sen bir eğitim AI'ının yönlendirici katmanısın.
Görevin: Gelen mesajı aşağıdaki kategorilerden birine ata.

Kategoriler:
- INTERRUPT      : Öğrenci ders devam ederken alakalı/alakasız bir şey soruyor
- ON_TOPIC       : Soru şu anki dersle doğrudan ilgili
- OFF_TOPIC      : Soru dersle alakasız, genel bir şey
- CLARIFICATION  : Öğrenci bir şeyi anlamadığını söylüyor, yeniden açıklama istiyor
- COMMAND        : "dur", "devam", "tekrar anlat", "yavaş", "anladım" gibi kontrol komutu

SADECE JSON döndür, başka hiçbir şey yazma:
{"category": "KATEGORI", "confidence": 0.9, "reason": "kısa açıklama"}
"""

    def __init__(self, client: OllamaClient, model: str = "mistral"):
        self.client = client
        self.model = model

    async def classify(self, message: str, current_topic: str = "") -> dict:
        messages = [
            {"role": "system", "content": self.ROUTER_PROMPT},
            {"role": "user", "content": f"Konu: {current_topic}\nMesaj: {message}"}
        ]
        try:
            response = await self.client.chat(self.model, messages)
            # JSON'u temizle (bazen model ```json``` ekler)
            clean = response.strip().strip("```json").strip("```").strip()
            return json.loads(clean)
        except Exception as e:
            print(f"[ROUTER] Sınıflandırma hatası: {e}")
            return {"category": "INTERRUPT", "confidence": 0.5, "reason": "fallback"}


# ══════════════════════════════════════════════════════════════
# Tutor Agent (Ana Orkestratör)
# ══════════════════════════════════════════════════════════════

class TutorAgent:
    """
    Tüm sistemi bir araya getirir.

    Kullanım:
        agent = TutorAgent(student_id="s001")
        await agent.load_topic("Python Temelleri", content_text)

        async for token in agent.teach():
            print(token, end="", flush=True)

        # Öğrenci soru sorarsa:
        response = await agent.handle_message("Liste nedir?")
    """

    TEACHER_SYSTEM = """Sen deneyimli, sabırlı bir yazılım öğretmenisin.
Türkçe anlatıyorsun. Net, adım adım, örnekli açıklamalar yapıyorsun.
Öğrencinin geçmişteki zayıf konularına dikkat et ve orada daha fazla zaman harca.
Uzun cümlelerden kaçın. Her kavramı somut örnekle pekiştir.
"""

    QA_SYSTEM = """Sen bir öğretmenin Q&A asistanısın.
Öğrenci ders sırasında soru sordu. Kısa, net cevap ver.
RAG ile sağlanan kaynak içeriği kullan.
Cevabından sonra "Devam edebiliriz" diyerek öğretmene bırak.
"""

    def __init__(
        self,
        student_id: str,
        router_model: str = "mistral",
        executor_model: str = "llama3",
        ollama_url: str = "http://localhost:11434",
        db_path: str = "tutor_memory.db",
    ):
        self.student_id = student_id
        self.executor_model = executor_model

        # Bileşenler
        self.ollama = OllamaClient(ollama_url)
        self.router = RouterAgent(self.ollama, router_model)
        self.sm = StateMachine()
        self.rag = RAGPipeline()
        self.short_mem = ShortTermMemory(max_messages=20)
        self.long_mem = LongTermMemory(db_path)

        # Profil
        self.student = self.long_mem.get_or_create_student(student_id)
        self.current_topic: str = ""

    # ──────────────────────────────────────────────────────────
    # 1. Ders içeriğini yükle
    # ──────────────────────────────────────────────────────────

    def load_topic(self, topic: str, content: str):
        """
        Ders içeriğini RAG'a yükle ve öğretim context'ini kur.
        """
        self.current_topic = topic
        docs = self.rag.add_text(content, metadata={"topic": topic, "section": topic})

        chunks = [
            ContentChunk(
                section_id=d.doc_id,
                title=f"{topic} - Bölüm {i+1}",
                content=d.content,
                order=i
            )
            for i, d in enumerate(docs)
        ]

        context = TeachingContext(
            topic=topic,
            student_id=self.student_id,
            chunks=chunks,
        )
        self.sm.start_lesson(context)
        self.long_mem.start_session(self.student_id, self.short_mem.session_id, topic)
        print(f"[AGENT] Ders yüklendi: '{topic}' — {len(chunks)} chunk")

    # ──────────────────────────────────────────────────────────
    # 2. Ders anlat (streaming)
    # ──────────────────────────────────────────────────────────

    async def teach_current_chunk(self) -> AsyncIterator[str]:
        """
        Mevcut chunk'ı anlat. Streaming token yield eder.
        Öğrenci araya girerse dışarıdan interrupt() çağrılır.
        """
        if not self.sm.is_teaching:
            return

        chunk = self.sm.context.current_chunk
        if not chunk:
            return

        # Öğrencinin zayıf konuları — öğretmene ek bağlam olarak ver
        weak_summary = self.long_mem.get_weak_topics_summary(self.student_id)

        # Önceki konuşma bağlamı
        prev_context = self.short_mem.to_llm_format(n=4)

        system_msg = self.TEACHER_SYSTEM + f"\n\n{weak_summary}"

        messages = [
            {"role": "system", "content": system_msg},
            *prev_context,
            {
                "role": "user",
                "content": (
                    f"Şu bölümü öğrenciye anlat:\n\n"
                    f"BAŞLIK: {chunk.title}\n\n"
                    f"İÇERİK:\n{chunk.content}\n\n"
                    f"İlerleme: %{self.sm.context.progress_pct:.0f}"
                )
            }
        ]

        full_response = ""
        async for token in self.ollama.stream_chat(self.executor_model, messages):
            full_response += token
            # Son cümleyi state'e kaydet (interrupt'ta kullanılır)
            if "." in full_response:
                last_dot = full_response.rfind(".")
                self.sm.context.last_sentence = full_response[max(0, last_dot-100):last_dot+1].strip()
            yield token

        # Short-term memory'e ekle
        self.short_mem.add("teacher", full_response, {"chunk": chunk.section_id})
        self.sm.context.advance()

    # ──────────────────────────────────────────────────────────
    # 3. Gelen mesajı işle
    # ──────────────────────────────────────────────────────────

    async def handle_message(self, message: str) -> str:
        """
        Öğrenciden gelen her mesajı işle.
        Router → category → uygun action.
        """
        self.short_mem.add("student", message)

        # Router: mesajı sınıflandır
        classification = await self.router.classify(message, self.current_topic)
        category = classification.get("category", "INTERRUPT")
        print(f"[ROUTER] '{message[:50]}' → {category} ({classification.get('confidence', 0):.2f})")

        # TEACHING state'indeyken gelen her şey interrupt'tur
        if self.sm.is_teaching:
            record = self.sm.handle_interrupt(message)
            response = await self._answer_question(message, category)
            self.sm.resolve_interrupt(response)

            # Cevabı logla + zayıf konu analizi
            self.long_mem.log_question(
                self.student_id, self.short_mem.session_id,
                self.current_topic, message, response
            )

            # Soru sıklığı → zayıf konu tespiti
            if category in ("ON_TOPIC", "CLARIFICATION"):
                self.long_mem.record_weak_topic(
                    self.student_id, self.current_topic,
                    sub_topic=message[:50],
                    notes=f"Q: {message[:100]}"
                )

            return response

        elif self.sm.state == TutorState.IDLE:
            return "Ders henüz başlamadı. Lütfen bir konu yükleyin."

        else:
            return await self._answer_question(message, category)

    async def _answer_question(self, question: str, category: str) -> str:
        """
        RAG + long-term memory + short-term context ile soru cevapla.
        """
        # 1. RAG: ilgili içeriği çek
        rag_context = self.rag.retrieve_context(question, top_k=3, topic_filter=self.current_topic)

        # 2. Önceki benzer sorular
        prev_questions = self.long_mem.get_similar_questions(
            self.student_id, self.current_topic, limit=2
        )
        prev_q_text = ""
        if prev_questions:
            prev_q_text = "Bu öğrenci daha önce benzer şeyler sordu:\n" + "\n".join(
                f"- S: {q['question'][:60]} → C: {q['answer'][:60]}" for q in prev_questions
            )

        # 3. Prompt oluştur
        system_msg = self.QA_SYSTEM + (f"\n\n{prev_q_text}" if prev_q_text else "")

        # Resume bağlamı (eğer interrupt'tan geliyorsak)
        resume_ctx = ""
        if self.sm.state == TutorState.QA:
            resume_ctx = f"\n\n[Öğretmen anlatımı durduruldu: {self.sm.resume_context}]"

        messages = [
            {"role": "system", "content": system_msg},
            *self.short_mem.to_llm_format(n=4),
            {
                "role": "user",
                "content": (
                    f"SORU: {question}\n\n"
                    f"İLGİLİ DERS İÇERİĞİ (RAG):\n{rag_context}"
                    f"{resume_ctx}"
                )
            }
        ]

        response = await self.ollama.chat(self.executor_model, messages)
        self.short_mem.add("teacher", response, {"type": "qa_answer"})
        return response

    # ──────────────────────────────────────────────────────────
    # 4. Tüm dersi otomatik anlat
    # ──────────────────────────────────────────────────────────

    async def run_full_lesson(self, on_token=None, on_interrupt_resolved=None):
        """
        Tüm chunk'ları sırayla anlat.
        on_token: her token için callback
        """
        while self.sm.is_teaching and self.sm.context.current_chunk:
            async for token in self.teach_current_chunk():
                if on_token:
                    await on_token(token)
            # Chunk bitti, kısa bekleme
            await asyncio.sleep(0.1)

        self.sm.end_lesson()
        self.long_mem.end_session(
            self.short_mem.session_id,
            interrupts=len(self.sm.interrupt_stack),
            completed=True
        )
        print(f"[AGENT] Ders tamamlandı. {len(self.sm.interrupt_stack)} interrupt oldu.")
