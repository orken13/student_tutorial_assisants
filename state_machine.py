"""
state_machine.py
────────────────
Öğretici ajanın kalbi: TEACHING → INTERRUPTED → Q&A → BACK_TO_TEACHING
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List
import time


class TutorState(Enum):
    IDLE        = "idle"         # Henüz ders başlamadı
    TEACHING    = "teaching"     # Ders anlatılıyor
    INTERRUPTED = "interrupted"  # Öğrenci araya girdi (geçiş anı)
    QA          = "qa"           # Soru-cevap modunda
    RESUMING    = "resuming"     # Kaldığı yerden devam ediyor


@dataclass
class ContentChunk:
    """Bir ders içerik parçası."""
    section_id: str
    title: str
    content: str
    order: int


@dataclass
class TeachingContext:
    """
    Öğretmen anlatırken tuttuğumuz anlık bağlam.
    Interrupt geldiğinde buraya bakarak kaldığımız yeri biliriz.
    """
    topic: str
    student_id: str
    chunks: List[ContentChunk] = field(default_factory=list)
    current_chunk_index: int = 0
    last_sentence: str = ""          # Son anlatılan cümle (resume için)
    started_at: float = field(default_factory=time.time)

    @property
    def current_chunk(self) -> Optional[ContentChunk]:
        if self.current_chunk_index < len(self.chunks):
            return self.chunks[self.current_chunk_index]
        return None

    @property
    def progress_pct(self) -> float:
        if not self.chunks:
            return 0.0
        return (self.current_chunk_index / len(self.chunks)) * 100

    def advance(self):
        """Bir sonraki chunk'a geç."""
        if self.current_chunk_index < len(self.chunks) - 1:
            self.current_chunk_index += 1
            return True
        return False  # Ders bitti


@dataclass
class InterruptRecord:
    """Bir interrupt olayının kaydı."""
    question: str
    asked_at: float = field(default_factory=time.time)
    answered: bool = False
    answer: str = ""
    # Interrupt anındaki pozisyon
    chunk_index: int = 0
    last_sentence: str = ""


class StateMachine:
    """
    Öğretici ajanın durum makinesi.

    Geçişler:
        IDLE → TEACHING          : ders başlar
        TEACHING → INTERRUPTED   : öğrenci soru sorar
        INTERRUPTED → QA         : sistem soruyu işlemeye başlar
        QA → RESUMING            : cevap verildi
        RESUMING → TEACHING      : kaldığı yerden devam
        TEACHING → IDLE          : ders bitti
    """

    def __init__(self):
        self.state: TutorState = TutorState.IDLE
        self.context: Optional[TeachingContext] = None
        self.interrupt_stack: List[InterruptRecord] = []
        self.history: List[dict] = []

    # ──────────────────────────────────────────────────────────
    # Durum geçişleri
    # ──────────────────────────────────────────────────────────

    def _transition(self, new_state: TutorState, reason: str = ""):
        old = self.state.value
        self.state = new_state
        entry = {"from": old, "to": new_state.value, "reason": reason, "t": time.time()}
        self.history.append(entry)
        print(f"[STATE] {old} → {new_state.value}" + (f" | {reason}" if reason else ""))

    def start_lesson(self, context: TeachingContext):
        """Ders başlat."""
        assert self.state == TutorState.IDLE, "Zaten ders var!"
        self.context = context
        self._transition(TutorState.TEACHING, f"topic={context.topic}")

    def handle_interrupt(self, question: str) -> InterruptRecord:
        """
        Öğrenci araya girdi.
        Anlık pozisyonu kaydet, QA moduna geç.
        """
        assert self.state == TutorState.TEACHING, "Interrupt sadece TEACHING'de olur"

        record = InterruptRecord(
            question=question,
            chunk_index=self.context.current_chunk_index,
            last_sentence=self.context.last_sentence,
        )
        self.interrupt_stack.append(record)

        self._transition(TutorState.INTERRUPTED, f"soru: {question[:60]}...")
        self._transition(TutorState.QA, "soruyu işliyorum")
        return record

    def resolve_interrupt(self, answer: str):
        """
        Soru cevaplandı, derse dön.
        """
        assert self.state == TutorState.QA, "Şu an QA'da değilim"
        assert self.interrupt_stack, "Interrupt kaydı yok"

        record = self.interrupt_stack[-1]
        record.answered = True
        record.answer = answer

        self._transition(TutorState.RESUMING, "cevap verildi")
        # Kaldığımız yere geri dön
        self.context.current_chunk_index = record.chunk_index
        self.context.last_sentence = record.last_sentence
        self._transition(TutorState.TEACHING, "kaldığı yerden devam")

    def end_lesson(self):
        """Ders tamamlandı."""
        self._transition(TutorState.IDLE, "ders bitti")

    # ──────────────────────────────────────────────────────────
    # Yardımcılar
    # ──────────────────────────────────────────────────────────

    @property
    def is_teaching(self):
        return self.state == TutorState.TEACHING

    @property
    def is_in_qa(self):
        return self.state == TutorState.QA

    @property
    def resume_context(self) -> str:
        """
        Derse devam ederken LLM'e verilecek bağlam.
        'Şu konuyu anlatıyordum, şu cümlede kalmıştım.'
        """
        if not self.context or not self.context.current_chunk:
            return ""
        chunk = self.context.current_chunk
        last = self.context.last_sentence
        return (
            f"Konu: '{chunk.title}' bölümü.\n"
            f"Son anlattığım nokta: \"{last}\"\n"
            f"Kaldığımız yerden devam ediyorum."
        )
