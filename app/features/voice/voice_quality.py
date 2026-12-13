"""Bounded speech samples for stable voice references, without conversation-specific rules."""
from app.features.voice.speaker_id import longest_spans

MIN_VOICE_SECONDS = 3.0
MAX_VOICE_SECONDS = 30.0
MIN_VOICE_SIMILARITY = .65


def sample_windows(spans, count=3, seconds=3.0):
    """Short continuous samples spread across the recording, rather than one long mixed interval."""
    choices = []
    for start, end in spans:
        length = end - start
        if length < seconds:
            continue
        if length < seconds * 2:
            choices.append((start, start + seconds))
        else:
            choices.extend((start + f * (length-seconds), start + f * (length-seconds) + seconds)
                           for f in ((i+.5)/count for i in range(count)))
    choices.sort()
    if len(choices) <= count:
        return choices
    return [choices[round(i*(len(choices)-1)/(count-1))] for i in range(count)]


def reference_spans(spans):
    # Keep silence/other voices out where the provider offers reliable speech spans.
    return longest_spans([(a, b) for a, b in spans if b-a >= .15], MAX_VOICE_SECONDS)


def nonoverlapping_spans(turns):
    result = {}
    for turn in turns:
        pieces = [(turn.start, turn.end)]
        for other in turns:
            if other.speaker == turn.speaker:
                continue
            next_pieces = []
            for a, b in pieces:
                if other.end <= a or other.start >= b:
                    next_pieces.append((a, b))
                else:
                    if a < other.start:
                        next_pieces.append((a, other.start))
                    if b > other.end:
                        next_pieces.append((other.end, b))
            pieces = next_pieces
        result.setdefault(turn.speaker, []).extend((a, b) for a, b in pieces if b-a >= .15)
    return result


def speech_only_spans(wav, spans):
    """Filter provider intervals with an independent speech detector, excluding long silence."""
    import wave
    try:
        import webrtcvad
    except ImportError:
        return spans
    from app.features.voice.channels import intervals
    from app.utils.audio import SAMPLE_RATE
    with wave.open(str(wav), "rb") as stream:
        pcm = stream.readframes(stream.getnframes())
    frame = int(.02 * SAMPLE_RATE) * 2
    vad = webrtcvad.Vad(2)
    mask = [vad.is_speech(pcm[i:i+frame], SAMPLE_RATE) for i in range(0, len(pcm)-frame+1, frame)]
    speech = intervals(mask, gap=.04)
    return [(max(a, x), min(b, y)) for a, b in spans for x, y in speech if min(b, y)-max(a, x) >= .15]


def normalized_mean(vectors):
    import math
    result = [sum(column)/len(vectors) for column in zip(*vectors)]
    length = math.sqrt(sum(x*x for x in result))
    return [x/length for x in result] if length else result


def stable_groups(vectors):
    from app.features.voice.speaker_id import cosine_similarity
    groups = []
    for vector in vectors:
        scores = [cosine_similarity(vector, normalized_mean(group)) for group in groups]
        if scores and max(scores) >= MIN_VOICE_SIMILARITY:
            groups[scores.index(max(scores))].append(vector)
        else:
            groups.append([vector])
    return sorted(groups, key=len, reverse=True)
