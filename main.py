"""
main.py
───────
FastAPI + WebSocket ile gerçek zamanlı tutor.

Endpoint'ler:
  POST /lesson/start          → ders başlat
  WS   /ws/{student_id}       → real-time konuşma kanalı
  GET  /student/{id}/profile  → öğrenci profili
  GET  /student/{id}/weak     → zayıf konular

WebSocket mesaj formatı:
  Gönderilen : {"type": "message", "content": "..."}
               {"type": "command", "content": "start|stop|resume"}
  Alınan     : {"type": "token",   "content": "..."}   ← streaming
               {"type": "state",   "content": "..."}   ← durum değişimi
               {"type": "done",    "content": "..."}   ← işlem bitti
               {"type": "error",   "content": "..."}
"""

import asyncio
import json
from typing import Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent import TutorAgent
from memory import LongTermMemory


# ══════════════════════════════════════════════════════════════
# Request modelleri
# ══════════════════════════════════════════════════════════════

class StartLessonRequest(BaseModel):
    student_id: str
    student_name: str = "Öğrenci"
    topic: str
    content: str                 # Ham ders metni
    router_model: str = "mistral"
    executor_model: str = "llama3"


# ══════════════════════════════════════════════════════════════
# In-memory agent registry
# Production'da Redis session store kullanılır
# ══════════════════════════════════════════════════════════════

active_agents: Dict[str, TutorAgent] = {}


# ══════════════════════════════════════════════════════════════
# App
# ══════════════════════════════════════════════════════════════

app = FastAPI(title="AI Tutor Agent", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────
# HTTP endpoint'ler
# ──────────────────────────────────────────────────────────

@app.post("/lesson/start")
async def start_lesson(req: StartLessonRequest):
    """Ders yükle ve agent'ı hazırla."""
    agent = TutorAgent(
        student_id=req.student_id,
        router_model=req.router_model,
        executor_model=req.executor_model,
    )
    agent.load_topic(req.topic, req.content)
    active_agents[req.student_id] = agent

    return {
        "status": "ready",
        "student_id": req.student_id,
        "topic": req.topic,
        "chunks": len(agent.sm.context.chunks) if agent.sm.context else 0,
    }


@app.get("/student/{student_id}/profile")
async def get_profile(student_id: str):
    mem = LongTermMemory()
    student = mem.get_or_create_student(student_id)
    weak = mem.get_weak_topics(student_id)
    return {"profile": student, "weak_topics": weak}


@app.get("/student/{student_id}/weak")
async def get_weak_topics(student_id: str):
    mem = LongTermMemory()
    topics = mem.get_weak_topics(student_id, limit=10)
    return {"student_id": student_id, "weak_topics": topics}


@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": len(active_agents)}


# ──────────────────────────────────────────────────────────
# WebSocket: gerçek zamanlı ders kanalı
# ──────────────────────────────────────────────────────────

@app.websocket("/ws/{student_id}")
async def websocket_endpoint(websocket: WebSocket, student_id: str):
    await websocket.accept()

    agent = active_agents.get(student_id)
    if not agent:
        await websocket.send_json({"type": "error", "content": "Agent bulunamadı. /lesson/start çağırın."})
        await websocket.close()
        return

    await _send(websocket, "state", f"Bağlandı. Durum: {agent.sm.state.value}")

    # Ders anlatma task'ı + mesaj dinleme task'ı paralel çalışır
    teach_task = None
    interrupt_event = asyncio.Event()  # Interrupt geldiğinde set edilir

    async def teaching_loop():
        """Arka planda ders anlatır."""
        while agent.sm.context and agent.sm.context.current_chunk:
            if not agent.sm.is_teaching:
                await asyncio.sleep(0.2)
                continue

            await _send(websocket, "state", f"TEACHING | {agent.sm.context.current_chunk.title}")

            async for token in agent.teach_current_chunk():
                await _send(websocket, "token", token)

                # Interrupt kontrolü
                if interrupt_event.is_set():
                    interrupt_event.clear()
                    break  # Token loop'tan çık, QA'ya geç

            if agent.sm.is_teaching:
                await _send(websocket, "chunk_done", "")
            await asyncio.sleep(0.05)

        if agent.sm.state.value != "qa":
            agent.sm.end_lesson()
            await _send(websocket, "done", "Ders tamamlandı 🎉")

    # Öğretim loop'unu başlat
    teach_task = asyncio.create_task(teaching_loop())

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {"type": "message", "content": raw}

            msg_type = data.get("type", "message")
            content = data.get("content", "")

            if msg_type == "command":
                await _handle_command(websocket, agent, content, interrupt_event)

            elif msg_type == "message":
                # Öğrenci mesaj gönderdi → interrupt
                interrupt_event.set()
                await _send(websocket, "state", "QA — soruyu işliyorum...")

                response = await agent.handle_message(content)
                await _send(websocket, "answer", response)
                await _send(websocket, "state", f"RESUMING | {agent.sm.resume_context[:80]}")

    except WebSocketDisconnect:
        print(f"[WS] {student_id} bağlantısı kesildi")
    finally:
        if teach_task:
            teach_task.cancel()
        active_agents.pop(student_id, None)


async def _handle_command(ws: WebSocket, agent: TutorAgent, command: str, interrupt_event: asyncio.Event):
    """Komut işleyici."""
    cmd = command.lower().strip()
    if cmd in ("dur", "pause", "stop"):
        interrupt_event.set()
        await _send(ws, "state", "Durduruldu.")
    elif cmd in ("devam", "resume", "continue"):
        await _send(ws, "state", f"Devam ediliyor... {agent.sm.resume_context[:80]}")
    elif cmd == "tekrar":
        # Mevcut chunk'ı bir geri al
        if agent.sm.context and agent.sm.context.current_chunk_index > 0:
            agent.sm.context.current_chunk_index -= 1
        await _send(ws, "state", "Tekrarlıyorum...")
    else:
        await _send(ws, "error", f"Bilinmeyen komut: {command}")


async def _send(ws: WebSocket, msg_type: str, content: str):
    try:
        await ws.send_json({"type": msg_type, "content": content})
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════
# Çalıştır
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
