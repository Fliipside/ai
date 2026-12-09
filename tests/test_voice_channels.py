import asyncio
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.features.voice.channels import IndependentChannels, independent_channels
from app.features.voice.pipeline import VoicePipeline
from app.features.voice.voice_quality import nonoverlapping_spans
from app.schemas.voice import SpeakerTurn, TranscriptSegment, Voiceprint
from tests.helpers import requires_ffmpeg, write_tone


def stereo(path, left, right, rate=16000):
    np = pytest.importorskip("numpy")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.column_stack([left, right]).astype('<i2').tobytes())
    return path


def test_independent_call_channels_and_ordinary_stereo_are_distinguished(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    class Vad:
        def __init__(self, mode): pass
        def is_speech(self, pcm, rate):
            return np.mean(np.frombuffer(pcm, dtype='<i2').astype(float)**2) > 10000
    monkeypatch.setitem(sys.modules, "webrtcvad", SimpleNamespace(Vad=Vad))
    count=16000*6
    t=np.arange(count)/16000
    wave1=8000*np.sin(2*np.pi*210*t)
    wave2=6000*np.sin(2*np.pi*320*t)
    left=np.where((t<2)|((t>=4)&(t<5)),wave1,0)
    right=np.where((t>=2)&(t<4),wave2,0)
    result=independent_channels(stereo(tmp_path/'call.wav',left,right),tmp_path)
    assert result is not None
    assert set(result.audio)=={'CHANNEL_0','CHANNEL_1'}
    assert all(result.clean_spans.values())
    # Gain changes and short delay do not turn a room stereo recording into two people.
    assert independent_channels(stereo(tmp_path/'room.wav',left,np.roll(left*.5,320)),tmp_path) is None
    assert independent_channels(stereo(tmp_path/'duplicate.wav',left,left),tmp_path) is None
    assert independent_channels(stereo(tmp_path/'silent-side.wav',left,np.zeros(count)),tmp_path) is None


def test_voice_reference_intervals_exclude_other_speakers():
    spans=nonoverlapping_spans([SpeakerTurn(start=0,end=5,speaker='A'),SpeakerTurn(start=2,end=3,speaker='B')])
    assert spans=={'A':[(0,2),(3,5)],'B':[]}


@requires_ffmpeg
def test_pipeline_transcribes_independent_channels_without_diarizing(tmp_path,monkeypatch):
    from app.features.voice import pipeline as module
    left=write_tone(tmp_path/'left.wav',seconds=5,rate=16000,channels=1)
    right=write_tone(tmp_path/'right.wav',seconds=5,rate=16000,channels=1)
    streams=IndependentChannels(audio={'C0':left,'C1':right},
        turns=[SpeakerTurn(start=0,end=5,speaker='C0'),SpeakerTurn(start=0,end=5,speaker='C1')],
        clean_spans={'C0':[(0,5)],'C1':[(0,5)]})
    monkeypatch.setattr(module,'independent_channels',lambda *args:streams)
    class Stt:
        async def transcribe(self,audio):
            return [TranscriptSegment(start=.5,end=1.5,text=audio.stem)]
    class Diarizer:
        def diarize(self,*args):raise AssertionError('must not downmix isolated speakers')
    class Embedder:
        name='test'
        def embed(self,audio,spans=None):return [1,0] if audio.stem=='left' else [0,1]
    result=asyncio.run(VoicePipeline(Stt(),Diarizer(),Embedder(),match_threshold=.75).analyze(
        write_tone(tmp_path/'call.wav',seconds=5),Voiceprint(engine='test',vector=[0,1])))
    assert {(u.text,u.role) for u in result.utterances}=={('left','customer'),('right','me')}
    assert len(result.speakers)==2


@requires_ffmpeg
def test_short_channel_speech_has_no_stored_voiceprint(tmp_path):
    class Embedder:
        name='test'
        def embed(self,*args):raise AssertionError('too little speech to embed safely')
    channels=IndependentChannels(audio={'C0':write_tone(tmp_path/'one.wav',1,rate=16000,channels=1)},
                                  turns=[],clean_spans={'C0':[(0,1)]})
    assert asyncio.run(VoicePipeline(None,None,Embedder())._channel_voices(channels))=={}


@requires_ffmpeg
def test_mono_refinement_uses_repeated_acoustic_evidence_not_a_fixed_count(tmp_path,monkeypatch):
    from app.features.voice import pipeline as module
    from app.schemas.voice import Diarization
    monkeypatch.setattr(module,'speech_only_spans',lambda audio,spans:spans)
    class Diarizer:
        def __init__(self):self.minimums=[]
        def diarize(self,audio):
            return Diarization(turns=[SpeakerTurn(start=0,end=30,speaker='mixed')],voice_spans={'mixed':[(0,30)]})
        def refine(self,audio,min_speakers):
            self.minimums.append(min_speakers)
            return Diarization(turns=[SpeakerTurn(start=0,end=15,speaker='A'),SpeakerTurn(start=15,end=30,speaker='B')],
                               voice_spans={'A':[(0,15)],'B':[(15,30)]})
    class Embedder:
        name='test'
        def embed(self,audio,spans=None):return [1,0] if spans[0][0]<15 else [0,1]
    diarizer=Diarizer()
    result,voices=asyncio.run(VoicePipeline(None,diarizer,Embedder())._mono_speakers(
        write_tone(tmp_path/'mono.wav',seconds=30,rate=16000,channels=1)))
    assert diarizer.minimums==[2]
    assert {t.speaker for t in result.turns}=={'A','B'}
    assert set(voices)=={'A','B'}


@requires_ffmpeg
def test_genuine_mono_speaker_is_not_forced_into_two_people(tmp_path,monkeypatch):
    from app.features.voice import pipeline as module
    from app.schemas.voice import Diarization
    monkeypatch.setattr(module,'speech_only_spans',lambda audio,spans:spans)
    class Diarizer:
        def diarize(self,audio):return Diarization(turns=[SpeakerTurn(start=0,end=30,speaker='A')],voice_spans={'A':[(0,30)]})
        def refine(self,*args):raise AssertionError('one stable voice is not evidence for two people')
    class Embedder:
        name='test'
        def embed(self,*args):return [1,0]
    result,voices=asyncio.run(VoicePipeline(None,Diarizer(),Embedder())._mono_speakers(
        write_tone(tmp_path/'mono.wav',seconds=30,rate=16000,channels=1)))
    assert len(voices)==1
    assert len({t.speaker for t in result.turns})==1
