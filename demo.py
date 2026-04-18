"""
demo.py
───────
Sistemi uçtan uca test eder.
Ollama çalışıyor olmalı: `ollama serve`
"""

import asyncio
import sys
sys.path.insert(0, ".")

from agent import TutorAgent

# ──────────────────────────────────────────────────────────
# Örnek ders içeriği
# ──────────────────────────────────────────────────────────

PYTHON_BASICS = """
Python'da Listeler

Liste nedir?
Liste, Python'da birden fazla değeri sıralı olarak tutan bir veri yapısıdır.
Köşeli parantez [] ile tanımlanır. İçindeki elemanlara index ile erişilir.
Index 0'dan başlar, yani ilk eleman 0. indexte bulunur.

Örnek:
    meyveler = ["elma", "armut", "muz"]
    print(meyveler[0])  # elma çıkar
    print(meyveler[2])  # muz çıkar

Listeye eleman ekleme:
append() metodu ile listenin sonuna eleman eklenebilir.
    meyveler.append("çilek")  # listeye çilek eklendi

Listeden eleman silme:
remove() ile değer belirtilerek, pop() ile index belirtilerek silinir.
    meyveler.remove("elma")   # elma silindi
    meyveler.pop(0)           # 0. index silindi

Liste uzunluğu:
len() fonksiyonu listenin eleman sayısını verir.
    print(len(meyveler))  # 3

Liste döngüsü:
for döngüsü ile listeki her elemana tek tek erişilebilir.
    for meyve in meyveler:
        print(meyve)

Liste dilimleme (slicing):
Listenin belirli bir bölümünü almak için iki nokta kullanılır.
    ilk_iki = meyveler[0:2]   # 0 ve 1. indexler
    son_iki = meyveler[-2:]   # son iki eleman

Liste metodları:
sort()     → Listeyi sıralar
reverse()  → Listeyi tersine çevirir
count(x)   → x'in kaç kez geçtiğini sayar
index(x)   → x'in ilk indexini verir
"""

# ──────────────────────────────────────────────────────────
# Simüle edilmiş ders (Ollama olmadan test)
# ──────────────────────────────────────────────────────────

async def demo_without_ollama():
    """
    Ollama olmadan state machine + memory'i test et.
    LLM çağrıları mock'lanır.
    """
    print("=" * 60)
    print("AI TUTOR AGENT — Demo (Mock Mode)")
    print("=" * 60)

    from state_machine import StateMachine, TeachingContext, ContentChunk, TutorState
    from memory import ShortTermMemory, LongTermMemory
    from rag import RAGPipeline, Document

    # 1. RAG kurulumu
    print("\n[1] RAG Pipeline kuruluyor...")
    rag = RAGPipeline()
    rag.add_text(PYTHON_BASICS, metadata={"topic": "Python Listeler"})
    print(f"    {len(rag.documents)} chunk oluşturuldu")

    # RAG sorgusu test
    results = rag.retrieve("liste nedir nasıl eklenir", top_k=2)
    print(f"    Sorgu test: {len(results)} sonuç geldi")
    if results:
        print(f"    En alakalı: {results[0][0].content[:80]}...")

    # 2. State Machine
    print("\n[2] State Machine test...")
    sm = StateMachine()
    print(f"    Başlangıç durumu: {sm.state.value}")

    chunks = [ContentChunk(f"c{i}", f"Bölüm {i}", c.content, i)
              for i, c in enumerate(rag.documents)]

    ctx = TeachingContext(topic="Python Listeler", student_id="test_s", chunks=chunks)
    sm.start_lesson(ctx)
    print(f"    Ders başladı: {sm.state.value} | Chunk: {sm.context.current_chunk.title}")

    # Interrupt simülasyonu
    print("\n[3] Interrupt simülasyonu...")
    sm.context.last_sentence = "Liste elemanlarına index ile erişilir."
    record = sm.handle_interrupt("append() ile eleman ekleyebilir miyim?")
    print(f"    Interrupt kaydedildi. Q&A state: {sm.state.value}")
    print(f"    Soru: {record.question}")
    print(f"    Kaldığı yer: {record.last_sentence}")

    # Cevap ver + resume
    sm.resolve_interrupt("Evet! append() listene eleman ekler. Örnek: liste.append('yeni')")
    print(f"    Resolve edildi. State: {sm.state.value}")
    print(f"    Resume context: {sm.resume_context}")

    # 3. Memory
    print("\n[4] Memory test...")
    lt_mem = LongTermMemory(":memory:")  # in-memory SQLite
    student = lt_mem.get_or_create_student("test_s", "Test Öğrenci")
    print(f"    Öğrenci profili oluşturuldu: {student.name}")

    lt_mem.record_weak_topic("test_s", "Python Listeler", "index erişimi")
    lt_mem.record_weak_topic("test_s", "Python Listeler", "index erişimi")  # 2. kez
    lt_mem.record_weak_topic("test_s", "Python Listeler", "append metodu")

    weak = lt_mem.get_weak_topics("test_s")
    print(f"    Zayıf konular: {weak}")
    print(f"    Özet: {lt_mem.get_weak_topics_summary('test_s')}")

    # 4. Short-term memory
    print("\n[5] Short-term memory test...")
    st_mem = ShortTermMemory(max_messages=10)
    st_mem.add("teacher", "Bugün listeleri öğreneceğiz.")
    st_mem.add("student", "Liste nedir?")
    st_mem.add("teacher", "Liste birden fazla değer tutan yapıdır.")
    st_mem.add("student", "append nasıl çalışır?")

    llm_format = st_mem.to_llm_format(n=4)
    print(f"    LLM format: {len(llm_format)} mesaj")
    for m in llm_format:
        print(f"      {m['role']}: {m['content'][:50]}")

    print("\n" + "=" * 60)
    print("✅ Tüm bileşenler çalışıyor!")
    print("=" * 60)
    print("\nOllama ile tam test için:")
    print("  1. ollama serve")
    print("  2. ollama pull mistral && ollama pull llama3")
    print("  3. pip install fastapi uvicorn httpx faiss-cpu sentence-transformers")
    print("  4. python main.py")
    print("  5. POST http://localhost:8000/lesson/start")
    print("  6. WS  ws://localhost:8000/ws/{student_id}")


# ──────────────────────────────────────────────────────────
# Ollama ile gerçek demo
# ──────────────────────────────────────────────────────────

async def demo_with_ollama():
    """Gerçek Ollama bağlantısı ile test."""
    print("\n[OLLAMA] Gerçek mod başlatılıyor...")

    agent = TutorAgent(
        student_id="ogrenci_001",
        router_model="mistral",
        executor_model="llama3",
    )

    agent.load_topic("Python Listeler", PYTHON_BASICS)
    print("Ders yüklendi.\n")

    # İlk chunk'ı anlat
    print("─" * 40)
    print("ÖĞRETMEN:")
    async for token in agent.teach_current_chunk():
        print(token, end="", flush=True)
    print("\n" + "─" * 40)

    # Öğrenci soru soruyor (interrupt)
    question = "append() ile eleman ekleyebilir miyim?"
    print(f"\nÖĞRENCİ: {question}")
    print("─" * 40)
    print("ÖĞRETMEN (Q&A):")
    response = await agent.handle_message(question)
    print(response)
    print("─" * 40)

    # Devam
    print("\n[Kaldığı yerden devam...]")
    print("ÖĞRETMEN:")
    async for token in agent.teach_current_chunk():
        print(token, end="", flush=True)
    print("\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true", help="Gerçek Ollama ile test")
    args = parser.parse_args()

    if args.ollama:
        asyncio.run(demo_with_ollama())
    else:
        asyncio.run(demo_without_ollama())
