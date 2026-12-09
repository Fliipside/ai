import asyncio
import tempfile
import wave
from pathlib import Path

from app.core.config import Settings
from app.core.errors import (
    AppError,
    AudioTooLongError,
    InvalidAudioError,
    VoiceBusyError,
    VoiceprintMismatchError,
)
from app.features.voice.channels import IndependentChannels, independent_channels
from app.features.voice.voice_quality import MIN_VOICE_SECONDS, MIN_VOICE_SIMILARITY, reference_spans, sample_windows, speech_only_spans, normalized_mean, stable_groups
from app.features.voice.merge import UNKNOWN_SPEAKER, assign_speakers
from app.features.voice.speaker_id import cosine_similarity, identify_roles, label_speakers, longest_spans
from app.providers.diarization import create_diarizer
from app.providers.diarization.base import SpeakerDiarizer
from app.providers.speaker_embedding import create_embedder
from app.providers.speaker_embedding.base import SpeakerEmbedder
from app.providers.stt.base import SpeechToText
from app.providers.stt.groq import GroqSpeechToText
from app.schemas.voice import (
    Diarization,
    Speaker,
    SpeakerRole,
    TranscriptSegment,
    Utterance,
    VoiceAnalysis,
    Voiceprint,
)
from app.utils.audio import (
    SAMPLE_RATE,
    AudioChunk,
    split_wav,
    to_wav_16k_mono,
    to_wav_16k,
    wav_duration,
)

# Seconds of each speaker's audio compared with the voiceprint.
SPEAKER_EMBED_SECONDS = 60


class VoicePipeline:
    """audio -> STT + diarization -> "me" identification -> merged utterances."""

    def __init__(
        self,
        stt: SpeechToText,
        diarizer: SpeakerDiarizer,
        embedder: SpeakerEmbedder,
        match_threshold: float | None = None,
        *,
        max_audio_seconds: float | None = None,
        enroll_min_seconds: float = 0.0,
        busy_retry_seconds: int = 60,
    ) -> None:
        self.stt = stt
        self.diarizer = diarizer
        self.embedder = embedder
        self.match_threshold = match_threshold
        self.max_audio_seconds = max_audio_seconds
        self.enroll_min_seconds = enroll_min_seconds
        self.busy_retry_seconds = busy_retry_seconds
        # One analysis at a time: the CPU models are the bottleneck, and a caller that
        # timed out may resend while the first run is still going.
        self._analyze_lock = asyncio.Lock()

    async def analyze(
        self,
        audio: Path,
        voiceprint: Voiceprint | None = None,
    ) -> VoiceAnalysis:
        if voiceprint is not None and self.match_threshold is None:
            raise AppError(
                status_code=503,
                code="VOICE_NOT_CONFIGURED",
                message="VOICE_MATCH_THRESHOLD가 설정되지 않았습니다.",
            )
        if voiceprint is not None and voiceprint.engine != self.embedder.name:
            raise VoiceprintMismatchError()
        if self._analyze_lock.locked():
            raise VoiceBusyError(self.busy_retry_seconds)

        async with self._analyze_lock:
            with tempfile.TemporaryDirectory() as tmp:
                # Convert at most one second past the limit, so a very long upload does not
                # hold the lock while ffmpeg decodes all of it; the extra second shows it is over.
                limit = self.max_audio_seconds + 1 if self.max_audio_seconds else None
                source = await asyncio.to_thread(to_wav_16k, audio, Path(tmp) / "source.wav", limit)
                if self.max_audio_seconds and wav_duration(source) > self.max_audio_seconds:
                    raise AudioTooLongError(self.max_audio_seconds)
                channel_result = await self._independent_speakers(source, Path(tmp))
                channels, channel_voices = channel_result if channel_result is not None else (None, None)
                if channels is not None:
                    voices = channel_voices
                    diarization = Diarization(turns=channels.turns)
                    channel_transcript = []
                    for speaker, channel in channels.audio.items():
                        chunks = await asyncio.to_thread(split_wav, channel, Path(tmp))
                        segments = await self._transcribe(chunks)
                        channel_transcript.extend((segment, speaker) for segment in segments)
                else:
                    wav = await asyncio.to_thread(to_wav_16k_mono, source, Path(tmp) / "audio.wav")
                    chunks = await asyncio.to_thread(split_wav, wav, Path(tmp))
                    # Fail an STT rate limit before running expensive diarization.
                    transcript = await self._transcribe(chunks)
                    diarization, voices = await self._mono_speakers(wav)

        turns = diarization.turns
        roles = self._identify_roles(voices, voiceprint)

        merged = (sorted(channel_transcript, key=lambda pair: (pair[0].start, pair[0].end, pair[1]))
                  if channels is not None else assign_speakers(transcript, turns))
        # Number speakers in the order they first speak in the transcript; speakers
        # with no transcribed sentence come after.
        labels = label_speakers(
            [speaker for _, speaker in merged if speaker != UNKNOWN_SPEAKER]
            + [turn.speaker for turn in sorted(turns, key=lambda turn: turn.start)],
            roles,
        )
        speech: dict[str, float] = {}
        for turn in turns:
            speech[turn.speaker] = speech.get(turn.speaker, 0.0) + turn.end - turn.start
        return VoiceAnalysis(
            speakers=[
                Speaker(
                    speaker=label,
                    role=roles.get(speaker, "unknown"),
                    speech_seconds=round(speech[speaker], 1),
                    voiceprint=voices.get(speaker),
                )
                for speaker, label in labels.items()
            ],
            utterances=[
                Utterance(
                    start=segment.start,
                    end=segment.end,
                    speaker=labels.get(speaker, speaker),
                    role=roles.get(speaker, "unknown"),
                    text=segment.text,
                )
                for segment, speaker in merged
            ],
        )

    async def enroll(self, audio: Path) -> Voiceprint:
        with tempfile.TemporaryDirectory() as tmp:
            # Same limit as analyze: convert one second past it at most, then reject, so a
            # very long upload is never decoded in full or embedded.
            limit = self.max_audio_seconds + 1 if self.max_audio_seconds else None
            wav = await asyncio.to_thread(
                to_wav_16k_mono, audio, Path(tmp) / "audio.wav", limit
            )
            if self.max_audio_seconds and wav_duration(wav) > self.max_audio_seconds:
                raise AudioTooLongError(self.max_audio_seconds)
            if wav_duration(wav) < self.enroll_min_seconds:
                raise InvalidAudioError(
                    f"목소리 등록에는 {self.enroll_min_seconds:g}초 이상의 음성이 필요합니다."
                )
            vector = await asyncio.to_thread(self.embedder.embed, wav)
        return Voiceprint(engine=self.embedder.name, vector=vector)

    async def _transcribe(self, chunks: list[AudioChunk]) -> list[TranscriptSegment]:
        # Sequential on purpose: the Groq free plan is rate limited.
        transcript = []
        for chunk in chunks:
            for segment in await self.stt.transcribe(chunk.path):
                transcript.append(
                    TranscriptSegment(
                        start=segment.start + chunk.offset,
                        end=segment.end + chunk.offset,
                        text=segment.text,
                    )
                )
        return transcript

    async def _mono_speakers(self, wav: Path):
        diarization = await asyncio.to_thread(self.diarizer.diarize, wav)
        refine = getattr(self.diarizer, "refine", None)
        labels = {t.speaker for t in diarization.turns}
        if len(labels) == 1 and callable(refine) and diarization.voice_spans is not None:
            spans = next(iter(diarization.voice_spans.values()), [])
            clean = await asyncio.to_thread(speech_only_spans, wav, spans)
            windows = sample_windows(clean, count=6)
            samples = []
            try:
                for window in windows:
                    samples.append(await asyncio.to_thread(self.embedder.embed, wav, [window]))
            except InvalidAudioError:
                samples = []
            groups = [g for g in stable_groups(samples) if len(g) >= 2]
            if len(groups) >= 2 and any(cosine_similarity(normalized_mean(x), normalized_mean(y)) < .65
                                        for i, x in enumerate(groups) for y in groups[i+1:]):
                # The minimum comes from independent acoustic evidence, never the test labels
                # or a caller-supplied participant count. More people may still be found.
                diarization = await asyncio.to_thread(refine, wav, len(groups))
        return diarization, await self._speaker_voices(wav, diarization)

    async def _speaker_voices(self, wav: Path, diarization: Diarization) -> dict[str, Voiceprint]:
        """Each speaker's voice as a vector comparable with an enrolled voiceprint.

        Use bounded, nonoverlapping speech when the provider supplies safe spans.
        Legacy providers can reuse centroids from the same embedding model.
        """
        reusable = (
            diarization.embeddings
            if diarization.embedding_engine == self.embedder.name
            else {}
        )
        spans: dict[str, list[tuple[float, float]]] = {}
        for turn in diarization.turns:
            spans.setdefault(turn.speaker, []).append((turn.start, turn.end))

        voices: dict[str, Voiceprint] = {}
        for speaker, speaker_spans in spans.items():
            if diarization.voice_spans is not None:
                clean = await asyncio.to_thread(speech_only_spans, wav, diarization.voice_spans.get(speaker, []))
                if sum(b-a for a, b in clean) < MIN_VOICE_SECONDS:
                    continue
                checks = []
                try:
                    for window in sample_windows(clean):
                        checks.append(await asyncio.to_thread(self.embedder.embed, wav, [window]))
                    if any(cosine_similarity(x, y) < MIN_VOICE_SIMILARITY
                           for i, x in enumerate(checks) for y in checks[i+1:]):
                        continue
                    vector = await asyncio.to_thread(self.embedder.embed, wav, reference_spans(clean))
                except InvalidAudioError:
                    continue
                voices[speaker] = Voiceprint(engine=self.embedder.name, vector=vector)
                continue
            vector = reusable.get(speaker)
            if vector is None:
                try:
                    vector = await asyncio.to_thread(
                        self.embedder.embed,
                        wav,
                        longest_spans(speaker_spans, SPEAKER_EMBED_SECONDS),
                    )
                except InvalidAudioError:
                    continue
            voices[speaker] = Voiceprint(engine=self.embedder.name, vector=vector)
        return voices

    async def _independent_speakers(self, source: Path, directory: Path):
        channels = await asyncio.to_thread(independent_channels, source, directory)
        if channels is None:
            return None
        voices = await self._channel_voices(channels)
        return (channels, voices) if voices is not None else None

    async def _channel_voices(self, channels: IndependentChannels) -> dict[str, Voiceprint] | None:
        voices = {}
        for speaker, audio in channels.audio.items():
            spans = channels.clean_spans[speaker]
            if sum(b-a for a, b in spans) < MIN_VOICE_SECONDS:
                # The channel still identifies this speaker in this recording; a fraction of
                # a second is not enough to identify them across recordings.
                continue
            windows = sample_windows(spans, count=6)
            vectors = []
            try:
                for window in windows:
                    vectors.append(await asyncio.to_thread(self.embedder.embed, audio, [window]))
                groups = stable_groups(vectors)
                established = [group for group in groups if len(group) >= 2]
                if len(established) >= 2 and any(cosine_similarity(normalized_mean(x), normalized_mean(y)) < .5
                                                for i, x in enumerate(established) for y in established[i+1:]):
                    return None
                if len(vectors) >= 2 and not established:
                    # Unstable short samples must not become a stored identity. Physical
                    # channel separation still helps the transcript in this recording.
                    continue
                if established:
                    vector = normalized_mean(established[0])
                else:
                    vector = await asyncio.to_thread(self.embedder.embed, audio, reference_spans(spans))
            except InvalidAudioError:
                continue
            voices[speaker] = Voiceprint(engine=self.embedder.name, vector=vector)
        return voices

    def _identify_roles(
        self,
        voices: dict[str, Voiceprint],
        voiceprint: Voiceprint | None,
    ) -> dict[str, SpeakerRole]:
        if voiceprint is None:
            return {}
        if any(len(voice.vector) != len(voiceprint.vector) for voice in voices.values()):
            # Same engine name but another embedding size: it was made by a different model.
            raise VoiceprintMismatchError()
        return identify_roles(
            {speaker: voice.vector for speaker, voice in voices.items()},
            voiceprint,
            engine=self.embedder.name,
            threshold=self.match_threshold,
        )


def build_voice_pipeline(settings: Settings) -> VoicePipeline:
    # Providers load their models on first use (or at startup with VOICE_PRELOAD_MODELS).
    return VoicePipeline(
        GroqSpeechToText(settings.groq_api_key.get_secret_value(), settings.groq_stt_model),
        create_diarizer(settings),
        create_embedder(settings),
        match_threshold=settings.voice_match_threshold,
        max_audio_seconds=settings.voice_max_audio_seconds,
        enroll_min_seconds=settings.voice_enroll_min_seconds,
        busy_retry_seconds=settings.voice_busy_retry_seconds,
    )


def preload_models(pipeline: VoicePipeline) -> None:
    """Run the local models once on a second of silence so they are loaded and warm."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "silence.wav"
        with wave.open(str(wav), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(b"\x00\x00" * SAMPLE_RATE)
        pipeline.diarizer.diarize(wav)
        pipeline.embedder.embed(wav)
