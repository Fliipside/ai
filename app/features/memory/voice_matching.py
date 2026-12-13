"""Compare #24 voiceprints without an LLM. Backend stores each person's reference voice."""

import math

from app.features.voice.speaker_id import cosine_similarity
from app.schemas.memory import CompanyMemory, Conversation, Person
from app.schemas.voice import Voiceprint

# Starting thresholds, to be calibrated against real recordings before claiming accuracy.
MIN_SIMILARITY = 0.75
MIN_MARGIN = 0.1


def usable(voice: Voiceprint) -> bool:
    return bool(voice.engine.strip() and voice.vector
                and all(math.isfinite(x) for x in voice.vector)
                and any(x != 0 for x in voice.vector))


def match_by_voice(memory: CompanyMemory, conversation: Conversation) -> dict[str, Person]:
    # Compare only customer/unknown labels present in this recording; never match our salesperson.
    speakers = {u.speaker for u in conversation.utterances if u.role != "me"}
    sellers = {u.speaker for u in conversation.utterances if u.role == "me"} | {"me"}
    scores: dict[str, list[tuple[float, Person]]] = {}
    for speaker, voice in conversation.voices.items():
        if speaker not in speakers or speaker in sellers or voice is None or not usable(voice):
            continue
        pairs = []
        for person in memory.people:
            known = person.voiceprint
            if (known is not None and usable(known) and voice.engine == known.engine
                    and len(voice.vector) == len(known.vector)):
                pairs.append((cosine_similarity(voice.vector, known.vector), person))
        scores[speaker] = sorted(pairs, key=lambda pair: pair[0], reverse=True)

    matched: dict[str, Person] = {}
    for speaker, pairs in scores.items():
        if not pairs:
            continue
        score, person = pairs[0]
        # Reject close alternatives both ways. A losing speaker must not fall back to their
        # second-best person merely because their best match was taken by another speaker.
        next_person = pairs[1][0] if len(pairs) > 1 else -1.0
        other_speakers = [s for label, candidates in scores.items() if label != speaker
                          for s, p in candidates if p.id == person.id]
        next_speaker = max(other_speakers, default=-1.0)
        if score >= MIN_SIMILARITY and score - max(next_person, next_speaker) >= MIN_MARGIN:
            matched[speaker] = person
    return matched


def remember_voice(person: Person, voice: Voiceprint) -> None:
    # Preserve the first usable reference. Automatically averaging uncertain later recordings
    # could gradually contaminate it with somebody else's voice.
    if usable(voice) and (person.voiceprint is None or not usable(person.voiceprint)):
        person.voiceprint = voice.model_copy(deep=True)
