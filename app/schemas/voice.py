from typing import Literal

from pydantic import BaseModel

SpeakerRole = Literal["me", "customer", "unknown"]


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class SpeakerTurn(BaseModel):
    start: float
    end: float
    speaker: str  # engine label, e.g. "SPEAKER_00"


class Diarization(BaseModel):
    turns: list[SpeakerTurn]
    # One vector per speaker label, from the embeddings the engine already made to tell
    # speakers apart. Empty when the engine does not give them.
    embeddings: dict[str, list[float]] = {}
    # Embedder name these vectors are comparable with (see SpeakerEmbedder.name), if any.
    embedding_engine: str | None = None
    # Reliable nonoverlapping speech intervals for reference extraction. None is the legacy
    # provider path; an empty mapping means no trustworthy reference speech was found.
    voice_spans: dict[str, list[tuple[float, float]]] | None = None


class Utterance(BaseModel):
    start: float
    end: float
    speaker: str  # "me", or "A", "B", "C"... per person
    role: SpeakerRole
    text: str


class Voiceprint(BaseModel):
    # Embeddings are only comparable when produced by the same engine and model, so this
    # also names the model when it is not the engine's default (e.g. "sherpa_onnx:<file>:<hash>").
    engine: str
    vector: list[float]


class Speaker(BaseModel):
    speaker: str
    role: SpeakerRole
    speech_seconds: float
    # This speaker's voice in this recording, comparable with an enrolled voiceprint of the
    # same engine; lets backend recognise the same customer across conversations.
    # None when no voice segment could be embedded.
    voiceprint: Voiceprint | None = None


class VoiceAnalysis(BaseModel):
    speakers: list[Speaker]
    utterances: list[Utterance]
