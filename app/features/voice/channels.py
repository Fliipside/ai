"""Conservatively recognize independent call channels; ordinary stereo stays on diarization."""

from dataclasses import dataclass
from pathlib import Path
import wave

from app.schemas.voice import SpeakerTurn
from app.utils.audio import SAMPLE_RATE

FRAME_SECONDS = .02
MIN_CHANNEL_SPEECH = .3


@dataclass
class IndependentChannels:
    audio: dict[str, Path]
    turns: list[SpeakerTurn]
    clean_spans: dict[str, list[tuple[float, float]]]


def intervals(mask, step=FRAME_SECONDS, *, pad=0.0, gap=.12):
    spans = []
    for i, active in enumerate(mask):
        if not active:
            continue
        start, end = i * step, (i + 1) * step
        if spans and start - spans[-1][1] <= gap:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    duration = len(mask) * step
    return [(max(0, a-pad), min(duration, b+pad)) for a, b in spans if b-a >= .08]


def independent_channels(wav: Path, directory: Path) -> IndependentChannels | None:
    with wave.open(str(wav), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (2, SAMPLE_RATE, 2):
            return None
        raw = stream.readframes(stream.getnframes())
    try:
        import numpy as np
        import webrtcvad
    except ImportError:
        return None
    samples = np.frombuffer(raw, dtype="<i2").reshape(-1, 2)
    frame = int(FRAME_SECONDS * SAMPLE_RATE)
    count = len(samples) // frame
    if count < 20:
        return None
    blocks = samples[:count*frame].astype(np.float32).reshape(count, frame, 2)
    energy = np.sqrt(np.mean(blocks**2, axis=1))
    if np.any(np.percentile(energy, 95, axis=0) < 20):
        return None
    # Duplicated mono, phase inversion, gain changes and small microphone delays must not
    # become two people. Ordinary room stereo usually shares the same energy envelope.
    envelope = np.log1p(energy)
    correlations = []
    for shift in range(-5, 6):
        left = envelope[max(shift, 0):min(count, count+shift), 0]
        right = envelope[max(-shift, 0):min(count, count-shift), 1]
        if min(np.std(left), np.std(right)) < 1e-5:
            return None
        correlations.append(float(np.corrcoef(left, right)[0, 1]))
    if max(correlations) > .55:
        return None
    flags = []
    for channel in range(2):
        vad = webrtcvad.Vad(2)
        pcm = samples[:count*frame, channel].copy().tobytes()
        flags.append(np.array([vad.is_speech(pcm[i*frame*2:(i+1)*frame*2], SAMPLE_RATE)
                               for i in range(count)], dtype=bool))
    # Telephone channels can contain quiet background noise that WebRTC labels as speech.
    # Estimate each track's own noise floor instead of borrowing a threshold from the
    # other microphone (their gains can differ widely).
    noise = np.percentile(energy, 20, axis=0)
    peak = np.percentile(energy, 95, axis=0)
    threshold = noise + .08 * np.maximum(peak-noise, 0)
    for c in range(2):
        flags[c] &= energy[:, c] > threshold[c]
    scale = np.maximum(np.percentile(energy, 95, axis=0), 1)
    normalized = energy / scale
    for c in range(2):
        flags[c] &= normalized[:, c] >= .25 * normalized[:, 1-c]
    # Each side must have independently active speech. A pair of room microphones with
    # shared speech, a silent second track, or independent background noise is insufficient.
    clean = [flags[c] & ~flags[1-c] & (normalized[:, c] > 2 * normalized[:, 1-c]) for c in range(2)]
    if any(mask.sum() * FRAME_SECONDS < MIN_CHANNEL_SPEECH for mask in clean):
        return None
    audio, turns, clean_spans = {}, [], {}
    for channel in range(2):
        label = f"CHANNEL_{channel}"
        path = directory / f"channel-{channel}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(samples[:, channel].copy().tobytes())
        audio[label] = path
        clean_spans[label] = intervals(clean[channel], gap=.04)
        turns += [SpeakerTurn(start=a, end=b, speaker=label) for a, b in intervals(flags[channel], pad=.06, gap=.16)]
    return IndependentChannels(audio=audio, turns=sorted(turns, key=lambda t: (t.start, t.speaker)),
                               clean_spans=clean_spans)
