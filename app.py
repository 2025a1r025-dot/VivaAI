import streamlit as st
import streamlit.components.v1 as components
import cv2
import html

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
    page_title="VivaAI | Interview Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background: #0b1120;
}

[data-testid="stSidebar"] {
    background: #111c30;
    border-right: 1px solid #263b56;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

h1, h2, h3, h4, p, label {
    color: #e2e8f0;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: #f8fafc;
    margin: 25px 0 15px 0;
}

.hero {
    background: linear-gradient(120deg, #142b49, #10213a, #132e4c);
    border: 1px solid #294564;
    border-radius: 18px;
    padding: 35px;
    margin-bottom: 25px;
    text-align: center;
}

.hero-title {
    color: #38bdf8;
    font-size: 46px;
    font-weight: 800;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 17px;
}

.hero-status {
    display: inline-block;
    margin-top: 15px;
    padding: 7px 16px;
    background: #123b35;
    color: #4ade80;
    border-radius: 30px;
    font-size: 12px;
    font-weight: bold;
}

.dashboard-card {
    background: linear-gradient(145deg, #14233a, #101b2e);
    border: 1px solid #293b55;
    border-radius: 14px;
    padding: 22px;
    min-height: 145px;
}

.card-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.card-value {
    color: #38bdf8;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
}

.card-description {
    color: #aab8ca;
    font-size: 13px;
    margin-top: 8px;
}

.question-card {
    background: #14233a;
    border: 1px solid #31506e;
    border-left: 5px solid #38bdf8;
    border-radius: 12px;
    padding: 25px;
    margin: 15px 0 20px 0;
}

.question-label {
    color: #38bdf8;
    font-size: 12px;
    font-weight: bold;
}

.question-text {
    color: #f8fafc;
    font-size: 21px;
    font-weight: 600;
    margin-top: 12px;
    line-height: 1.6;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #94a3b8;
}

.footer-title {
    color: #38bdf8;
    font-size: 30px;
    font-weight: 800;
}

div.stButton > button {
    width: 100%;
    min-height: 43px;
    border-radius: 9px;
    border: 1px solid #2563eb;
    background: linear-gradient(100deg, #2563eb, #0891b2);
    color: white;
    font-weight: 650;
}

div.stButton > button:hover {
    border-color: #38bdf8;
    color: white;
}

.stTextArea textarea {
    background: #14233a;
    color: white;
}

hr {
    border-color: #26364c;
}

</style>
""", unsafe_allow_html=True)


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

    if not audio_bytes:
        return None

    if (
        len(audio_bytes) >= 12
        and audio_bytes[:4] == b"RIFF"
        and audio_bytes[8:12] == b"WAVE"
    ):
        return "audio/wav"

    if audio_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"

    if audio_bytes.startswith(b"ID3"):
        return "audio/mpeg"

    if (
        len(audio_bytes) >= 2
        and audio_bytes[0] == 0xFF
        and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return "audio/mpeg"

    if len(audio_bytes) >= 8 and audio_bytes[4:8] == b"ftyp":
        return "audio/mp4"

    return mime_type


# =========================================================
# AUDIO PLAYER
# =========================================================

def display_recorded_audio():

    saved_audio = st.session_state.recorded_audio

    if not saved_audio:
        return

    audio_bytes = saved_audio.get("bytes")

    if not audio_bytes:
        st.warning("No audio data available.")
        return

    mime_type = saved_audio.get("mime_type")

    audio_format = detect_audio_format(
        audio_bytes,
        mime_type
    )

    st.markdown("### 🔊 Recorded Answer")

    if audio_format:
        st.audio(audio_bytes, format=audio_format)
    else:
        st.warning("Unable to identify audio format.")


# =========================================================
# HEADER
# =========================================================

st.html("""
<div class="hero">

    <div class="hero-title">VivaAI.</div>

    <div class="hero-subtitle">
        Your Personal AI-Powered Interview & Viva Preparation Platform
    </div>

    <div class="hero-status">
        ● AI SYSTEM ACTIVE
    </div>

</div>
""")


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
# SIDEBAR
# =========================================================

with st.sidebar:

    st.html("""
    <h2 style="color:#38bdf8;">VivaAI.</h2>
    <p style="color:#94a3b8;font-size:11px;letter-spacing:1px;">
        AI INTERVIEW WORKSPACE
    </p>
    """)

    st.divider()

    st.markdown("### ⚙️ Viva Configuration")

    subject = st.selectbox(
        "Select Subject",
        available_subjects,
        key="subject_select"
    )

    topics = get_available_topics(subject)

    if topics:
        topic = st.selectbox(
            "Select Topic",
            topics,
            key="topic_select"
        )
    else:
        topic = None
        st.warning("No topics available.")

    if topic is not None:
        difficulties = get_available_difficulties(subject, topic)
    else:
        difficulties = []

    if difficulties:
        difficulty = st.selectbox(
            "Select Difficulty",
            difficulties,
            key="difficulty_select"
        )
    else:
        difficulty = None
        st.warning("No difficulty levels available.")

    st.divider()

    st.markdown("### 📷 Camera Controls")

    start_camera = st.button(
        "▶️ Start Camera Monitoring",
        key="start_camera_button"
    )

    stop_camera = st.button(
        "⏹️ Stop Camera Monitoring",
        key="stop_camera_button"
    )

    st.divider()

    st.markdown("### ⚡ System Features")

    st.markdown("""
    ✓ AI Speech Recognition

    ✓ Smart Question Selection

    ✓ Answer Evaluation

    ✓ Camera Monitoring
    """)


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

    st.html("""
    <div class="section-heading">
        📷 Live Camera Monitoring
    </div>
    """)

    monitor = st.session_state.get("camera_monitor")

    if monitor is None:
        st.info(
            "Start camera monitoring from the sidebar "
            "to view your live camera dashboard."
        )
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
        "Not detected"
    )

    multiple_face_frames = results.get(
        "multiple_face_frames", 0
    )

    max_faces_seen = results.get(
        "max_faces_seen", 0
    )

    status = results.get("status", "Not started")
    error_message = results.get("error_message", "")

    visibility = (
        face_frames / total_frames * 100
        if total_frames > 0
        else 0
    )

    visibility = max(0, min(100, visibility))

    preview_col, stats_col = st.columns([1, 1.3])

    with preview_col:

        st.markdown("#### 👤 Live Preview")

        try:

            frame = monitor.get_latest_frame()

            if frame is not None:

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )

            else:
                st.info("Waiting for camera frames...")

        except Exception as error:
            st.warning(f"Preview unavailable: {error}")

    with stats_col:

        c1, c2 = st.columns(2)

        c1.metric("Camera Status", status)
        c2.metric("Faces Detected", face_count)

        c3, c4 = st.columns(2)

        c3.metric("Head Direction", head_pose)
        c4.metric("Face Visibility", f"{visibility:.1f}%")

        st.progress(visibility / 100)

        c5, c6 = st.columns(2)

        c5.metric("Frames Processed", total_frames)
        c6.metric("Face-Visible Frames", face_frames)

        c7, c8 = st.columns(2)

        c7.metric("Multiple-Face Frames", multiple_face_frames)
        c8.metric("Maximum Faces Seen", max_faces_seen)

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
# VIVA WORKSPACE
# =========================================================

st.html("""
<div class="section-heading">
    🚀 Your Viva Workspace
</div>
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.html("""
    <div class="dashboard-card">
        <div class="card-label">SELECTED SUBJECT</div>
        <div class="card-value">📚 Learn</div>
        <div class="card-description">
            Choose your subject and topic
        </div>
    </div>
    """)

with col2:
    st.html("""
    <div class="dashboard-card">
        <div class="card-label">AI QUESTION ENGINE</div>
        <div class="card-value">🎯 Practice</div>
        <div class="card-description">
            Get questions based on difficulty
        </div>
    </div>
    """)

with col3:
    st.html("""
    <div class="dashboard-card">
        <div class="card-label">PERFORMANCE ANALYSIS</div>
        <div class="card-value">📊 Improve</div>
        <div class="card-description">
            Review your answers and feedback
        </div>
    </div>
    """)


# =========================================================
# GENERATE QUESTION
# =========================================================

st.html("""
<div class="section-heading">
    📝 Start Your Viva
</div>
""")

if st.button(
    "🎯 Generate Viva Question",
    key="generate_question_button"
):

    monitor = st.session_state.camera_monitor

    if topic is None or difficulty is None:
        st.warning("Select a valid subject, topic and difficulty.")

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
                st.error("Quiz blocked: multiple faces detected.")

            elif face_count == 0:
                st.warning("No face detected. Try again.")

            elif not monitor.is_face_detected(max_age_seconds=3):
                st.warning("Face verification failed.")

            else:

                question_data = get_random_question(
                    subject=subject,
                    topic=topic,
                    difficulty=difficulty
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
            "Question unavailable."
        )

        question_difficulty = question_data.get(
            "difficulty",
            difficulty or "Not specified"
        )

        question_topic = question_data.get(
            "topic",
            topic or "Not specified"
        )

    else:

        question_text = str(question_data)
        question_difficulty = difficulty or "Not specified"
        question_topic = topic or "Not specified"

    st.html("""
    <div class="section-heading">
        📌 Your Question
    </div>
    """)

    safe_question = html.escape(str(question_text))

    st.html(f"""
    <div class="question-card">
        <div class="question-label">VIVA QUESTION</div>
        <div class="question-text">{safe_question}</div>
    </div>
    """)

    c1, c2 = st.columns(2)

    c1.info(f"Topic: {question_topic}")
    c2.info(f"Difficulty: {question_difficulty}")

    st.divider()


    # =====================================================
    # RECORD ANSWER
    # =====================================================

    st.html("""
    <div class="section-heading">
        🎤 Record Your Answer
    </div>
    """)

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
                and monitor.is_face_detected(max_age_seconds=3)
            )

        except Exception:
            face_verified = False

    if multiple_faces_detected:

        st.error("Recording blocked: multiple faces detected.")

    elif face_verified:

        audio_data = mic_recorder(
            start_prompt="🔴 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=True,
            use_container_width=True,
            format="wav",
            key="viva_mic_recorder"
        )

        if audio_data:

            audio_bytes = audio_data.get("bytes")

            if audio_bytes:

                st.session_state.recorded_audio = audio_data

                st.success("Audio recorded successfully!")

            else:
                st.error("No audio data received. Record again.")

    else:

        st.warning(
            "Recording requires an active camera "
            "and exactly one recently detected face."
        )

    display_recorded_audio()

    st.divider()


    # =====================================================
    # SPEECH TO TEXT
    # =====================================================

    st.html("""
    <div class="section-heading">
        🗣️ Speech-to-Text
    </div>
    """)

    if st.button(
        "Convert Speech to Text",
        key="transcribe_button"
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

                    st.error("Transcription blocked: multiple faces detected.")

                elif face_count != 1:

                    st.warning("Transcription requires exactly one face.")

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

                        st.session_state.transcribed_answer = transcript.strip()

                        st.session_state.editable_answer = transcript.strip()

                        st.session_state.evaluation_result = None

                        st.rerun()

            except Exception as error:

                st.error(f"Transcription failed: {error}")


    # =====================================================
    # ANSWER INPUT
    # =====================================================

    st.html("""
    <div class="section-heading">
        ✍️ Your Answer
    </div>
    """)

    st.text_area(
        "Type or edit your answer:",
        key="editable_answer",
        height=150
    )


    # =====================================================
    # EVALUATE ANSWER
    # =====================================================

    st.html("""
    <div class="section-heading">
        📊 Answer Evaluation
    </div>
    """)

    if st.button(
        "✅ Evaluate My Answer",
        key="evaluate_button"
    ):

        monitor = st.session_state.camera_monitor

        if monitor is None or not st.session_state.camera_started:

            st.warning("Start camera monitoring first.")

        else:

            try:

                results = monitor.get_results()

                face_count = results.get("current_face_count", 0)

                if face_count > 1:

                    st.error("Evaluation blocked: multiple faces detected.")

                elif face_count != 1:

                    st.warning("Evaluation requires exactly one face.")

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
                                answer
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

        st.html("""
        <div class="section-heading">
            📋 Evaluation Report
        </div>
        """)

        score = evaluation.get("score", 0)

        matched_concepts = evaluation.get("matched_concepts", [])

        missing_concepts = evaluation.get("missing_concepts", [])

        concept_coverage = evaluation.get("concept_coverage", 0)

        feedback = evaluation.get(
            "feedback",
            "No feedback available."
        )

        c1, c2 = st.columns(2)

        c1.metric("Answer Score", f"{score}/100")

        c2.metric("Concept Coverage", f"{concept_coverage}%")

        try:

            numeric_score = float(score)

            st.progress(max(0.0, min(1.0, numeric_score / 100)))

        except (TypeError, ValueError):
            pass

        st.markdown("#### ✅ Correct Concepts")

        if matched_concepts:

            for concept in matched_concepts:
                st.write(f"✓ {concept}")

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
                ""
            )

            if expected_answer:

                with st.expander("View Expected Answer"):
                    st.write(expected_answer)

        if st.button(
            "🔄 Start Another Question",
            key="new_question_button"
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

st.html("""
<div class="footer">

    <div class="footer-title">VivaAI.</div>

    <p>AI-Powered Mock Viva and Interview Evaluator</p>

    <p>Practise. Improve. Perform Better.</p>

    <small>
        Built with Python, Streamlit, Whisper, OpenCV and MediaPipe.
    </small>

</div>
""")