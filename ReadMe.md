# AI Tutor Agent

RAG + Stateful Agent + Interrupt Handling + Memory sistemi.
Mülakat sorusunun tam cevabı: öğretmen ders anlatırken öğrenci araya girerse ne olur?

---

## Mimari

```
ÖĞRETMEN ANLATIYOR
      ↓
  [INTERRUPT]  ← öğrenci soru sorar
      ↓
  RAG ile cevap üret
      ↓
  kaldığı yerden devam
```

State akışı:
```
IDLE → TEACHING → INTERRUPTED → QA → RESUMING → TEACHING → IDLE
```

---

## Dosyalar

### `state_machine.py`
Sistemin kalbi. Mülakatta eksik kalan kısım tam olarak burada.

- `TutorState` — 5 durum: IDLE, TEACHING, INTERRUPTED, QA, RESUMING
- `TeachingContext` — ders anlatılırken tutulan anlık bağlam (hangi chunk'tayız, son cümle neydi)
- `InterruptRecord` — interrupt anında chunk index ve son cümleyi kaydeder
- `StateMachine.handle_interrupt()` — öğrenci soru sorunca çağrılır, pozisyonu dondurur
- `StateMachine.resolve_interrupt()` — cevap verilince çağrılır, kaldığı yerden devam eder
- `StateMachine.resume_context` → LLM'e "şu konuyu anlatıyordum, şu cümlede kalmıştım" metnini üretir

---

### `rag.py`
Ders içeriklerini embed edip sorgulayan katman.

- `RAGPipeline.add_text()` — ham metni chunk'lara böler, FAISS'e ekler
- `RAGPipeline.retrieve()` — öğrencinin sorusuna en alakalı chunk'ları getirir
- `RAGPipeline.retrieve_context()` — retrieve sonucunu tek string'e birleştirir, LLM prompt'una hazır hale getirir
- Embedding için `sentence-transformers` (all-MiniLM-L6-v2), vector store olarak `FAISS`
- sentence-transformers yüklenemezse keyword overlap fallback'e düşer

---

### `memory.py`
İki katmanlı memory sistemi.

**ShortTermMemory** (RAM):
- Anlık konuşmayı max 20 mesaj sliding window ile tutar
- `to_llm_format()` — teacher/student rollerini assistant/user'a çevirir, LLM'e gönderilecek listeyi döner
- `get_conversation_summary()` — öğrencinin son sorduklarını özetler

**LongTermMemory** (SQLite):
- `get_or_create_student()` — öğrenci profili oluşturur veya getirir
- `record_weak_topic()` — öğrenci bir konuda tekrar takılırsa sayacı artırır
- `get_weak_topics_summary()` — zayıf konuları LLM'e verilecek metin olarak döner
- `log_question()` — her soru-cevabı kayıt altına alır
- `get_similar_questions()` — aynı konuda daha önce ne sorulmuştu, cache gibi kullanılır

---

### `agent.py`
Tüm bileşenleri birbirine bağlayan orkestratör.

**OllamaClient**:
- `chat()` — tek seferlik istek, tüm cevabı döner
- `stream_chat()` — token token yield eder, real-time UI için

**RouterAgent** (Mistral):
- Gelen mesajı sınıflandırır: INTERRUPT / ON_TOPIC / OFF_TOPIC / CLARIFICATION / COMMAND
- JSON döner, agent buna göre akışı yönetir

**TutorAgent** (ana orkestratör):
- `load_topic()` — ders içeriğini RAG'a yükler, state machine'i başlatır
- `teach_current_chunk()` — mevcut chunk'ı streaming olarak anlatır, LLM'e zayıf konu context'i verir
- `handle_message()` — öğrenciden gelen her mesajı işler (router → interrupt → answer → resume)
- `_answer_question()` — RAG + short-term + long-term memory birleştirir, cevap üretir

---

### `main.py`
FastAPI + WebSocket sunucusu.

- `POST /lesson/start` — ders içeriğini yükler, agent'ı hazırlar
- `WS /ws/{student_id}` — real-time ders kanalı
- `GET /student/{id}/profile` — öğrenci profili
- `GET /student/{id}/weak` — zayıf konular

WebSocket'te iki async task paralel çalışır:
- `teaching_loop` — arka planda ders anlatır
- mesaj dinleme — öğrenci yazınca interrupt_event set edilir, teaching_loop durur

---

### `demo.py`
Sistemi test etmek için.

```bash
# Ollama olmadan (tüm bileşenleri mock ile test eder):
python demo.py

# Ollama ile (gerçek LLM):
python demo.py --ollama
```

---

## Kurulum

```bash
pip install fastapi uvicorn httpx faiss-cpu sentence-transformers numpy pydantic

# Ollama modelleri:
ollama pull mistral
ollama pull llama3
```

## Çalıştırma

```bash
# Sunucuyu başlat:
python main.py

# Ders yükle:
curl -X POST http://localhost:8000/lesson/start \
  -H "Content-Type: application/json" \
  -d '{
    "student_id": "s001",
    "topic": "Python Listeler",
    "content": "Liste nedir? ..."
  }'

# WebSocket ile bağlan (wscat veya frontend):
wscat -c ws://localhost:8000/ws/s001

# Mesaj gönder (öğrenci sorusu → interrupt tetiklenir):
{"type": "message", "content": "append nasıl çalışır?"}

# Komut gönder:
{"type": "command", "content": "tekrar"}
```

---

## Mülakat sorusuna tam cevap

> "Bu sistemi RAG + stateful agent architecture ile kurarım.
> Ders içeriklerini vector database'e koyarım.
> Ama asıl kritik nokta conversation state ve interrupt handling olur.
> Öğretmenin anlattığı akışı bir state olarak tutarım.
> Öğrenci soru sorduğunda akışı pause ederim, RAG ile cevap üretirim,
> sonra kaldığı state'ten devam ederim.
> Ayrıca öğrenci bazlı memory tutarak kişiselleştirme sağlarım."