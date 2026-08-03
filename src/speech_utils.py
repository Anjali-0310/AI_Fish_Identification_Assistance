"""
speech_utils.py
---------------
Speech-to-Text (STT) and Text-to-Speech (TTS) helpers.

STT: browser mic recordings (e.g. from the streamlit-mic-recorder widget)
     come as webm/ogg — NOT real WAV, even if labeled .wav — because that's
     what the browser's MediaRecorder API actually produces. We use pydub
     (backed by a bundled ffmpeg binary via imageio-ffmpeg, so no manual
     ffmpeg install is needed) to convert to real PCM WAV first, then
     transcribe with speech_recognition via Google's free Web Speech API.
TTS: uses `gTTS` (Google Text-to-Speech) to synthesize an MP3 file that the
     Streamlit app can play back with st.audio().
"""

import io
import os
import tempfile

import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment

# Point pydub at a bundled ffmpeg binary so conversion works out of the box,
# without requiring the user to manually install ffmpeg and add it to PATH.
try:
    import imageio_ffmpeg
    AudioSegment.converter = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass  # falls back to system ffmpeg on PATH if imageio-ffmpeg isn't installed


def _convert_to_wav_bytes(audio_bytes: bytes) -> bytes:
    """
    Convert arbitrary browser-recorded audio (webm/ogg/mp3/etc.) into real
    PCM WAV bytes that speech_recognition can actually read.
    """
    audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
    # Downmix to mono + 16kHz — standard, reliable input for speech recognition
    audio_segment = audio_segment.set_channels(1).set_frame_rate(16000)
    wav_buffer = io.BytesIO()
    audio_segment.export(wav_buffer, format="wav")
    wav_buffer.seek(0)
    return wav_buffer.read()


def speech_to_text(audio_path: str) -> str:
    """
    Transcribe an audio file to text using Google's Web Speech API.
    Accepts real WAV/AIFF/FLAC files.
    """
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_path) as source:
        audio_data = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return "[Could not understand audio — please try again.]"
    except sr.RequestError as e:
        return f"[Speech recognition service error: {e}]"


def speech_to_text_from_bytes(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """
    Convenience wrapper for in-memory audio (e.g. from a Streamlit mic widget).
    Converts to real WAV first regardless of the source format.
    """
    try:
        wav_bytes = _convert_to_wav_bytes(audio_bytes)
    except Exception as e:
        return f"[Couldn't process the recorded audio: {e}]"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name
    try:
        return speech_to_text(tmp_path)
    finally:
        os.remove(tmp_path)


def text_to_speech(text: str, out_path: str = None, lang: str = "en") -> str:
    """
    Synthesize `text` to an MP3 file and return its path.
    If out_path is None, a temp file is created and its path returned.
    """
    if out_path is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        out_path = tmp.name
        tmp.close()

    tts = gTTS(text=text, lang=lang)
    tts.save(out_path)
    return out_path


def text_to_speech_bytes(text: str, lang: str = "en") -> bytes:
    """Return synthesized speech as raw MP3 bytes (handy for st.audio())."""
    tts = gTTS(text=text, lang=lang)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


if __name__ == "__main__":
    # quick manual test of TTS only (STT needs a real audio file to test against)
    path = text_to_speech("This is a test of the fish assistant voice output.")
    print(f"Saved test speech to: {path}")