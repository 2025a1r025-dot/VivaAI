import streamlit as st
import cv2

from streamlit_mic_recorder import mic_recorder

from modules.question_engine import (
    load_questions,
    get_available_subjects,
    get_available_topics,
    get_available_difficulties,
    get_random_question,
)

from modules.speech_to_text import transcribe_audio
from modules.answer_evaluator import evaluate_answer
from modules.camera_monitor import CameraMonitor


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="VivaAI - Mock Viva Evaluator",
    page_icon="🎓",
    layout="wide",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: bold;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: bold;
        margin-top: 15px;
        margin-bottom: 10px;
    }

    div.stButton > button {
        width: 100%;
        min-height: 42px;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "camera_monitor": None,
    "current_question": None,
    "recorded_audio": None,
    "transcribed_answer": "",
    "evaluation_result": None,
    "editable_answer": "",
    "camera_started": False,
    "question_message": "",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# AUDIO FORMAT DETECTION
# =========================================================

def detect_audio_format(audio_bytes, mime_type=None):
    """Identify common audio formats from their file signatures."""

    if not audio_bytes:
        return None

    # WAV
    if (
        len(audio_bytes) >= 12
        and audio_bytes[:4] == b"RIFF"
        and audio_bytes[8:12] == b"WAVE"
    ):
        return "audio/wav"

    # WebM
    if audio_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"

    # MP3
    if audio_bytes.startswith(b"ID3"):
        return "audio/mpeg"

    if (
        len(audio_bytes) >= 2
        and audio_bytes[0] == 0xFF
        and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return "audio/mpeg"

    # MP4/M4A
    if len(audio_bytes) >= 8 and audio_bytes[4:8] == b"ftyp":
        return "audio/mp4"

    return mime_type


# =========================================================
# AUDIO PLAYER
# =========================================================

def display_recorded_audio():
    """Display the saved recording and provide playback."""

    saved_audio = st.session_state.recorded_audio

    if not saved_audio:
        return

    audio_bytes = saved_audio.get("bytes")

    if not audio_bytes:
        st.warning("No audio data is available.")
        return

    mime_type = saved_audio.get("mime_type")

    detected_format = detect_audio_format(
        audio_bytes,
        mime_type,
    )

    st.markdown("### 🔊 Listen to Your Recorded Answer")

    st.write("Audio size:", f"{len(audio_bytes):,} bytes")

    st.write(
        "Audio format:",
        detected_format or "Unknown",
    )

    if detected_format:
        st.audio(
            audio_bytes,
            format=detected_format,
        )
    else:
        st.warning(
            "The audio format could not be identified. "
            "Playback may not work until the format is identified."
        )


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🎓 VivaAI</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Mock Viva and Interview Evaluation System'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# =========================================================
# LOAD QUESTIONS
# =========================================================

try:
    question_bank = load_questions()
    available_subjects = get_available_subjects()

except Exception as error:
    st.error(f"Unable to load questions: {error}")
    st.stop()

if not question_bank or not available_subjects:
    st.error("No questions found in data/questions.json.")
    st.stop()


# =========================================================
# SIDEBAR SETTINGS
# =========================================================

with st.sidebar:

    st.header("⚙️ Viva Settings")

    subject = st.selectbox(
        "Select Subject",
        available_subjects,
        key="subject_select",
    )

    topics = get_available_topics(subject)

    if topics:
        topic = st.selectbox(
            "Select Topic",
            topics,
            key="topic_select",
        )
    else:
        topic = None
        st.warning("No topics available.")

    if topic is not None:
        difficulties = get_available_difficulties(
            subject,
            topic,
        )
    else:
        difficulties = []

    if difficulties:
        difficulty = st.selectbox(
            "Select Difficulty",
            difficulties,
            key="difficulty_select",
        )
    else:
        difficulty = None
        st.warning("No difficulty levels available.")

    st.divider()

    st.subheader("📷 Camera Controls")

    start_camera = st.button(
        "▶️ Start Camera Monitoring",
        key="start_camera_button",
    )

    stop_camera = st.button(
        "⏹️ Stop Camera Monitoring",
        key="stop_camera_button",
    )


# =========================================================
# START CAMERA
# =========================================================

if start_camera:

    try:
        old_monitor = st.session_state.camera_monitor

        if old_monitor is not None:
            try:
                old_monitor.stop()
            except Exception:
                pass

        monitor = CameraMonitor()

        st.session_state.camera_monitor = monitor

        monitor.start()

        st.session_state.camera_started = True

        st.success("Camera monitoring started.")

    except Exception as error:
        st.session_state.camera_started = False
        st.error(f"Unable to start camera: {error}")


# =========================================================
# STOP CAMERA
# =========================================================

if stop_camera:

    monitor = st.session_state.camera_monitor

    if monitor is not None:
        try:
            monitor.stop()
        except Exception:
            pass

    st.session_state.camera_started = False

    st.info("Camera monitoring stopped.")


# =========================================================
# LIVE CAMERA DASHBOARD
# =========================================================

@st.fragment(run_every="2s")
def display_camera_statistics():

    monitor = st.session_state.get("camera_monitor")

    if monitor is None:
        st.info("Start camera monitoring to see the live preview.")
        return

    try:
        results = monitor.get_results()
    except Exception as error:
        st.error(f"Camera statistics error: {error}")
        return

    total_frames = results.get("total_frames", 0)
    face_frames = results.get("face_detected_frames", 0)

    face_count = results.get("current_face_count", 0)

    head_pose = results.get(
        "current_head_pose",
        "Not detected",
    )

    multiple_face_frames = results.get(
        "multiple_face_frames",
        0,
    )

    max_faces_seen = results.get("max_faces_seen", 0)

    status = results.get("status", "Not started")

    error_message = results.get("error_message", "")

    visibility = (
        face_frames / total_frames * 100
        if total_frames > 0
        else 0
    )

    visibility = max(0, min(100, visibility))

    st.markdown(
        '<div class="section-title">📷 Live Camera Monitoring</div>',
        unsafe_allow_html=True,
    )

    preview_col, stats_col = st.columns([1, 1.3])

    with preview_col:

        st.markdown("#### 👤 Live Preview")

        try:
            frame = monitor.get_latest_frame()

            if frame is not None:
                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                st.image(
                    frame_rgb,
                    channels="RGB",
                    width="stretch",
                )
            else:
                st.info("Waiting for camera frames...")

        except Exception as error:
            st.warning(f"Preview unavailable: {error}")

    with stats_col:

        col1, col2 = st.columns(2)

        col1.metric("Camera Status", status)

        col2.metric("Faces Detected", face_count)

        col3, col4 = st.columns(2)

        col3.metric("Head Direction", head_pose)

        col4.metric("Face Visibility", f"{visibility:.1f}%")

        st.progress(visibility / 100)

        col5, col6 = st.columns(2)

        col5.metric("Frames Processed", total_frames)

        col6.metric("Face-Visible Frames", face_frames)

        col7, col8 = st.columns(2)

        col7.metric("Multiple-Face Frames", multiple_face_frames)

        col8.metric("Maximum Faces Seen", max_faces_seen)

        if error_message:
            st.error(f"Camera error: {error_message}")

        elif status != "Running":
            st.warning("Camera is not running.")

        elif face_count == 0:
            st.warning("No face detected.")

        elif face_count > 1:
            st.error("Multiple faces detected. Quiz is blocked.")

        else:
            st.success("Exactly one face detected.")

    st.divider()


display_camera_statistics()


# =========================================================
# GENERATE QUESTION
# =========================================================

st.markdown(
    '<div class="section-title">📝 Viva Question</div>',
    unsafe_allow_html=True,
)

if st.button(
    "🎯 Generate Viva Question",
    key="generate_question_button",
):

    monitor = st.session_state.camera_monitor

    if topic is None or difficulty is None:

        st.warning("Select a valid subject, topic, and difficulty.")

    elif monitor is None or not st.session_state.camera_started:

        st.error("Start camera monitoring before beginning the quiz.")

    else:

        try:
            results = monitor.get_results()

            face_count = results.get("current_face_count", 0)

            status = results.get("status", "Not started")

            error_message = results.get("error_message", "")

            if error_message:

                st.error(f"Camera error: {error_message}")

            elif status != "Running":

                st.error("Camera is not running.")

            elif face_count > 1:

                st.error(
                    "🚫 Quiz blocked: multiple faces detected. "
                    "Only one face is allowed."
                )

            elif face_count == 0:

                st.warning("No face detected. Try again.")

            elif not monitor.is_face_detected(max_age_seconds=3):

                st.warning("Face verification failed. Try again.")

            else:

                question_data = get_random_question(
                    subject=subject,
                    topic=topic,
                    difficulty=difficulty,
                )

                if question_data:

                    st.session_state.current_question = question_data

                    st.session_state.recorded_audio = None

                    st.session_state.transcribed_answer = ""

                    st.session_state.evaluation_result = None

                    st.session_state.editable_answer = ""

                    st.session_state.question_message = (
                        "Question generated successfully!"
                    )

                    st.rerun()

                else:

                    st.warning("No matching question was found.")

        except Exception as error:
            st.error(f"Question generation failed: {error}")


if st.session_state.question_message:
    st.success(st.session_state.question_message)


# =========================================================
# DISPLAY QUESTION
# =========================================================

question_data = st.session_state.current_question

if question_data:

    if isinstance(question_data, dict):

        question_text = question_data.get(
            "question",
            "Question unavailable.",
        )

        question_difficulty = question_data.get(
            "difficulty",
            difficulty or "Not specified",
        )

        question_topic = question_data.get(
            "topic",
            topic or "Not specified",
        )

    else:

        question_text = str(question_data)

        question_difficulty = difficulty or "Not specified"

        question_topic = topic or "Not specified"

    st.subheader("Your Question")

    st.info(question_text)

    col1, col2 = st.columns(2)

    col1.write(f"**Topic:** {question_topic}")

    col2.write(f"**Difficulty:** {question_difficulty}")

    st.divider()

    # =====================================================
    # RECORD ANSWER
    # =====================================================

    st.markdown(
        '<div class="section-title">🎤 Record Your Answer</div>',
        unsafe_allow_html=True,
    )

    monitor = st.session_state.camera_monitor

    face_verified = False
    multiple_faces_detected = False

    if monitor is not None and st.session_state.camera_started:

        try:
            results = monitor.get_results()

            face_count = results.get("current_face_count", 0)

            status = results.get("status", "Not started")

            multiple_faces_detected = face_count > 1

            face_verified = (
                status == "Running"
                and face_count == 1
                and monitor.is_face_detected(
                    max_age_seconds=3
                )
            )

        except Exception:
            face_verified = False

    if multiple_faces_detected:

        st.error(
            "Recording blocked because multiple faces are detected."
        )

    elif face_verified:

        audio_data = mic_recorder(
            start_prompt="🔴 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=True,
            use_container_width=True,
            format="wav",
            key="viva_mic_recorder",
        )

        if audio_data:

            audio_bytes = audio_data.get("bytes")

            if audio_bytes:

                st.session_state.recorded_audio = audio_data

                st.success("Audio recorded successfully!")

                st.write(
                    "Audio size:",
                    f"{len(audio_bytes):,} bytes",
                )

                st.write(
                    "Recorder MIME type:",
                    audio_data.get("mime_type", "Not provided"),
                )

                detected_format = detect_audio_format(
                    audio_bytes,
                    audio_data.get("mime_type"),
                )

                st.write(
                    "Detected audio format:",
                    detected_format or "Unknown",
                )

            else:

                st.error(
                    "No audio data was received. Please record again."
                )

    else:

        st.warning(
            "Recording requires an active camera and exactly "
            "one recently detected face."
        )

    # Persistent audio player
    display_recorded_audio()

    st.divider()

    # =====================================================
    # SPEECH TO TEXT
    # =====================================================

    st.markdown(
        '<div class="section-title">🗣️ Speech-to-Text</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "Convert Speech to Text",
        key="transcribe_button",
    ):

        monitor = st.session_state.camera_monitor

        if monitor is None or not st.session_state.camera_started:

            st.warning("Start camera monitoring first.")

        elif not st.session_state.recorded_audio:

            st.warning("Record your answer first.")

        else:

            try:
                results = monitor.get_results()

                face_count = results.get("current_face_count", 0)

                if face_count > 1:

                    st.error(
                        "Transcription blocked: multiple faces detected."
                    )

                elif face_count != 1:

                    st.warning(
                        "Transcription requires exactly one visible face."
                    )

                elif not monitor.is_face_detected(max_age_seconds=3):

                    st.warning("Face verification failed.")

                else:

                    audio_bytes = (
                        st.session_state.recorded_audio.get("bytes")
                    )

                    with st.spinner("Transcribing your answer..."):

                        transcript = transcribe_audio(audio_bytes)

                        if not isinstance(transcript, str):
                            transcript = str(transcript)

                        st.session_state.transcribed_answer = (
                            transcript.strip()
                        )

                        st.session_state.editable_answer = (
                            transcript.strip()
                        )

                        st.session_state.evaluation_result = None

                        st.rerun()

            except Exception as error:
                st.error(f"Transcription failed: {error}")

    # =====================================================
    # ANSWER INPUT
    # =====================================================

    st.subheader("Your Answer")

    st.text_area(
        "Type or edit your answer:",
        key="editable_answer",
        height=150,
    )

    # =====================================================
    # EVALUATE ANSWER
    # =====================================================

    st.markdown(
        '<div class="section-title">📊 Answer Evaluation</div>',
        unsafe_allow_html=True,
    )

    if st.button(
        "✅ Evaluate My Answer",
        key="evaluate_button",
    ):

        monitor = st.session_state.camera_monitor

        if monitor is None or not st.session_state.camera_started:

            st.warning("Start camera monitoring first.")

        else:

            try:
                results = monitor.get_results()

                face_count = results.get("current_face_count", 0)

                if face_count > 1:

                    st.error(
                        "Evaluation blocked: multiple faces detected."
                    )

                elif face_count != 1:

                    st.warning(
                        "Evaluation requires exactly one visible face."
                    )

                elif not monitor.is_face_detected(max_age_seconds=3):

                    st.warning("Face verification failed.")

                else:

                    answer = st.session_state.editable_answer.strip()

                    if not answer:

                        st.warning("Please enter your answer.")

                    else:

                        with st.spinner("Evaluating your answer..."):

                            evaluation = evaluate_answer(
                                question_text,
                                answer,
                            )

                            st.session_state.evaluation_result = evaluation

                            st.rerun()

            except Exception as error:
                st.error(f"Evaluation failed: {error}")

    # =====================================================
    # EVALUATION REPORT
    # =====================================================

    evaluation = st.session_state.evaluation_result

    if evaluation:

        st.subheader("📋 Evaluation Report")

        score = evaluation.get("score", 0)

        matched_concepts = evaluation.get(
            "matched_concepts",
            [],
        )

        missing_concepts = evaluation.get(
            "missing_concepts",
            [],
        )

        concept_coverage = evaluation.get(
            "concept_coverage",
            0,
        )

        feedback = evaluation.get(
            "feedback",
            "No feedback available.",
        )

        col1, col2 = st.columns(2)

        col1.metric("Answer Score", f"{score}/100")

        col2.metric(
            "Concept Coverage",
            f"{concept_coverage}%",
        )

        try:
            numeric_score = float(score)

            st.progress(
                max(0.0, min(1.0, numeric_score / 100))
            )

        except (TypeError, ValueError):
            pass

        st.markdown("#### ✅ Correct Concepts")

        if matched_concepts:

            for concept in matched_concepts:
                st.write(f"• {concept}")

        else:

            st.write("No expected concepts were matched.")

        st.markdown("#### 📌 Concepts to Improve")

        if missing_concepts:

            for concept in missing_concepts:
                st.write(f"• {concept}")

        else:

            st.success("All expected concepts were identified.")

        st.markdown("#### 💡 Feedback")

        st.info(feedback)

        if isinstance(question_data, dict):

            expected_answer = question_data.get(
                "expected_answer",
                "",
            )

            if expected_answer:

                with st.expander("View Expected Answer"):
                    st.write(expected_answer)

        if st.button(
            "🔄 Start Another Question",
            key="new_question_button",
        ):

            st.session_state.current_question = None

            st.session_state.recorded_audio = None

            st.session_state.transcribed_answer = ""

            st.session_state.evaluation_result = None

            st.session_state.editable_answer = ""

            st.session_state.question_message = ""

            st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        VivaAI — AI-Powered Mock Viva and Interview Evaluator
        <br>
        Practise. Improve. Perform Better.
    </div>
    """,
    unsafe_allow_html=True,
)