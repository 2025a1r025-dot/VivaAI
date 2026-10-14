import whisper
import tempfile
import os


# =====================================================
# LOAD WHISPER MODEL
# =====================================================

print("Loading Whisper model...")

model = whisper.load_model("base")

print("Whisper model loaded successfully.")


# =====================================================
# SPEECH TO TEXT
# =====================================================

def transcribe_audio(audio_bytes):
    """
    Convert recorded audio bytes into text using Whisper.
    """

    if not audio_bytes:
        raise ValueError(
            "No audio data received. Please record your answer again."
        )

    temp_audio_path = None

    try:

        # Save audio bytes to a temporary WAV file
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_audio:

            temp_audio.write(audio_bytes)
            temp_audio_path = temp_audio.name

        # Check whether the recording contains data
        file_size = os.path.getsize(temp_audio_path)

        print("Audio file size:", file_size, "bytes")

        if file_size < 1000:
            raise ValueError(
                "The recording is too short or contains insufficient audio."
            )

        # Transcribe audio using Whisper
        result = model.transcribe(
            temp_audio_path,
            fp16=False
        )

        text = result.get("text", "").strip()

        print("Whisper transcription:", repr(text))

        if not text:
            print(
                "Whisper did not recognize any speech in this recording."
            )

        return text

    except Exception as error:

        print("Transcription error:", str(error))

        raise

    finally:

        # Remove the temporary audio file
        if (
            temp_audio_path
            and os.path.exists(temp_audio_path)
        ):

            os.remove(temp_audio_path)