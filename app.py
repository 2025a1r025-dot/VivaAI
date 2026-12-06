import streamlit as st
import cv2
import html
import json

from streamlit_mic_recorder import mic_recorder

from modules.question_engine import (
    get_available_subjects,
    get_available_topics,
    generate_ai_question,
)

from modules.speech_to_text import transcribe_audio

from modules.trained_evaluator import (
    evaluate_trained_answer,
    generate_concept_feedback
)

from modules.camera_monitor import CameraMonitor

from modules.database import (
    initialize_database,
    save_evaluation,
    get_evaluation_history,
    get_performance_summary
)

from modules.auth import (
    initialize_auth_database,
    register_user,
    login_user
)


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="VivaAI | Interview Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. DATABASE INITIALIZATION
# =========================================================

try:
    # Create users table first.
    initialize_auth_database()

    # Create evaluations table and add user_id if necessary.
    initialize_database()

except Exception as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --purple: #7542E8;
    --purple-light: #9B70F5;
    --charcoal: #171717;
    --background: #F7F8FA;
    --muted: #858585;
    --border: #EEEEF2;
}

.stApp { background: var(--background); color: #252525; }
[data-testid="stHeader"] { background: var(--background); }
.block-container { max-width: 1500px; padding-top: 1.5rem; padding-bottom: 3rem; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { color: var(--charcoal) !important; font-family: 'Space Grotesk', sans-serif; }
p, label { color: #454545; }

[data-testid="stSidebar"] { background: var(--charcoal); border-right: none; }
[data-testid="stSidebar"] * { color: #FFFFFF; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #D1D5DB; }

.section-heading {
    font-family: 'Space Grotesk', sans-serif; font-size: 23px;
    font-weight: 700; color: var(--charcoal); margin: 25px 0 15px 0;
}
.hero {
    background: #FFFFFF; border: 1px solid var(--border); border-radius: 20px;
    padding: 30px; margin-bottom: 25px; text-align: left;
    box-shadow: 0 4px 20px rgba(0,0,0,0.03);
}
.hero-title { color: var(--purple); font-family: 'Space Grotesk', sans-serif; font-size: 40px; font-weight: 800; }
.hero-subtitle { color: #777777; font-size: 15px; }
.hero-status {
    display: inline-block; margin-top: 15px; padding: 7px 15px;
    background: #F0EAFE; color: var(--purple); border-radius: 30px;
    font-size: 12px; font-weight: 700;
}
.dashboard-card {
    background: #FFFFFF; border: 1px solid var(--border); border-radius: 17px;
    padding: 23px; min-height: 150px; box-shadow: 0 3px 15px rgba(0,0,0,0.025);
}
.card-label { color: var(--muted); font-size: 12px; font-weight: 700; letter-spacing: 1px; }
.card-value { color: var(--purple); font-size: 26px; font-weight: 800; margin-top: 12px; }
.card-description { color: var(--muted); font-size: 13px; margin-top: 8px; }
.question-card {
    background: #FFFFFF; border: 1px solid var(--border); border-left: 5px solid var(--purple);
    border-radius: 15px; padding: 25px; margin: 15px 0 20px 0;
    box-shadow: 0 3px 15px rgba(0,0,0,0.025);
}
.question-label { color: var(--purple); font-size: 12px; font-weight: 800; }
.question-text { color: #252525; font-size: 21px; font-weight: 600; margin-top: 12px; line-height: 1.6; }

div.stButton > button {
    width: 100%; min-height: 43px; border-radius: 10px; border: 1px solid var(--purple);
    background: var(--purple); color: #FFFFFF !important; font-weight: 650;
    transition: 0.2s ease;
}
div.stButton > button:hover { background: #6032CC; border-color: #6032CC; color: #FFFFFF !important; }
.stTextInput input, .stTextArea textarea {
    background: #FFFFFF !important; color: #252525 !important;
    border: 1px solid #E5E5EB !important; border-radius: 10px !important;
}
.stSelectbox div[data-baseweb="select"] > div { background: #FFFFFF; border-radius: 10px; border-color: #E5E5EB; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid var(--border); padding: 17px; border-radius: 14px; }
[data-testid="stMetricValue"] { color: var(--purple); }
button[data-baseweb="tab"] { color: #777777; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--purple); border-bottom-color: var(--purple); }
.stProgress > div > div > div { background-color: var(--purple); }
hr { border-color: var(--border); }
[data-testid="stAlert"] { border-radius: 12px; }
.footer { text-align: center; padding: 25px; color: var(--muted); }
.footer-title { color: var(--purple); font-size: 30px; font-weight: 800; }
/* =========================================
   TEXT VISIBILITY AND CONTRAST FIX
========================================= */

/* Sidebar text */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #FFFFFF;
}

/* Sidebar dropdown selected values */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: #171717 !important;
}

/* Dropdown options */
[data-baseweb="popover"] *,
[role="listbox"] *,
[role="option"] {
    color: #171717 !important;
    background-color: #FFFFFF;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea {
    color: #171717 !important;
    background-color: #FFFFFF !important;
}

/* Main page text */
.stApp p,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #252525;
}

/* Buttons */
div.stButton > button {
    background-color: #7542E8 !important;
    color: #FFFFFF !important;
    border: 1px solid #7542E8 !important;
}

div.stButton > button p,
div.stButton > button span {
    color: #FFFFFF !important;
}

/* Metrics */
[data-testid="stMetricLabel"] {
    color: #555555 !important;
}

[data-testid="stMetricValue"] {
    color: #7542E8 !important;
}

/* Alerts */
[data-testid="stAlert"] p {
    color: #252525 !important;
}

/* Captions */
.stCaption,
[data-testid="stCaptionContainer"] p {
    color: #666666 !important;
}
            </style>
""", unsafe_allow_html=True)


# =========================================================
# 3A. LOGIN AND REGISTRATION
# =========================================================

if "logged_in_user" not in st.session_state:
    st.session_state.logged_in_user = None


if st.session_state.logged_in_user is None:

    st.markdown("""
        <h1 style="text-align:center;color:#7542E8;font-family:Space Grotesk,sans-serif;">
            VivaAI
        </h1>
        <p style="text-align:center;color:#777777;">
            AI-Powered Mock Viva and Interview Evaluator
        </p>
    """, unsafe_allow_html=True)

    left, center, right = st.columns([1, 1.2, 1])

    with center:

        login_tab, register_tab = st.tabs(
            ["Login", "Create Account"]
        )

        # LOGIN

        with login_tab:

            st.subheader("Welcome Back")

            login_email = st.text_input(
                "Email Address",
                key="login_email"
            )

            login_password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button(
                "Login",
                key="login_button",
                use_container_width=True
            ):

                if not login_email or not login_password:

                    st.warning("Enter your email and password.")

                else:

                    user = login_user(
                        login_email,
                        login_password
                    )

                    if user:

                        st.session_state.logged_in_user = user
                        st.rerun()

                    else:

                        st.error("Invalid email or password.")

        # REGISTRATION

        with register_tab:

            st.subheader("Create Your Account")

            register_name = st.text_input(
                "Full Name",
                key="register_name"
            )

            register_email = st.text_input(
                "Email Address",
                key="register_email"
            )

            register_password = st.text_input(
                "Create Password",
                type="password",
                key="register_password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                key="confirm_password"
            )

            if st.button(
                "Register",
                key="register_button",
                use_container_width=True
            ):

                if register_password != confirm_password:

                    st.error("Passwords do not match.")

                else:

                    success, message = register_user(
                        register_name,
                        register_email,
                        register_password
                    )

                    if success:

                        st.success(message)
                        st.info("You can now log in.")

                    else:

                        st.error(message)

    st.stop()


# =========================================================
# 4. SESSION STATE
# =========================================================

defaults = {

    "camera_monitor": None,
    "current_question": None,
    "recorded_audio": None,
    "transcribed_answer": "",
    "evaluation_result": None,
    "camera_started": False,
    "question_message": "",
    "question_source": "",
    "generated_question_history": {},
    "answer_widget_version": 0,
    "topics_cache_subject": None,
    "topics_cache": [],
    "viva_paused": False,
    "viva_pause_reason": "",
    "viva_conditions_clear": False,

    "adaptive_difficulty": None,
    "adaptive_feedback": "",
    "adaptive_attempt_count": 0,
    "adaptive_session_key": None,

}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. ADAPTIVE DIFFICULTY
# =========================================================

def get_next_difficulty(score, current_difficulty):

    levels = ["Easy", "Medium", "Hard"]

    current_index = levels.index(current_difficulty)

    if score >= 80:

        next_index = min(current_index + 1, 2)

        message = (
            "Excellent performance! "
            "Your next question will be more difficult."
        )

    elif score < 50:

        next_index = max(current_index - 1, 0)

        message = (
            "Keep practising! "
            "Your next question will be easier."
        )

    else:

        next_index = current_index

        message = (
            "Good effort! "
            "Your difficulty level will remain unchanged."
        )

    return levels[next_index], message


# =========================================================
# 6. PROCTORING FUNCTIONS
# =========================================================

def pause_viva(reason):

    st.session_state.viva_paused = True
    st.session_state.viva_pause_reason = reason
    st.session_state.viva_conditions_clear = False


def is_viva_paused():

    return st.session_state.viva_paused


def check_proctoring():

    monitor = st.session_state.camera_monitor

    if monitor is None or not st.session_state.camera_started:

        return False, "Camera monitoring is not active."

    try:

        results = monitor.get_results()

    except Exception:

        return False, "Unable to read camera status."

    if results.get("status") != "Running":

        return False, "Camera monitoring has stopped."

    if results.get("violation_active", False):

        return False, results.get(
            "violation_message",
            "Proctoring violation detected."
        )

    if results.get("current_face_count", 0) != 1:

        return False, "Exactly one face must be visible."

    if not monitor.is_face_detected(max_age_seconds=3):

        return False, "Face verification failed."

    return True, ""


def refresh_proctoring_state():

    if st.session_state.current_question is None:
        return

    valid, reason = check_proctoring()

    if not valid:

        pause_viva(reason)

    elif st.session_state.viva_paused:

        st.session_state.viva_conditions_clear = True


# =========================================================
# 7. ANSWER WIDGET KEY
# =========================================================

def get_answer_widget_key():

    return (
        f"editable_answer_"
        f"{st.session_state.answer_widget_version}"
    )


# =========================================================
# 8. AUDIO FORMAT DETECTION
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
# 9. AUDIO PLAYER
# =========================================================

def display_recorded_audio():

    saved_audio = st.session_state.recorded_audio

    if not saved_audio:
        return

    audio_bytes = saved_audio.get("bytes")

    if not audio_bytes:

        st.warning("No audio data available.")
        return

    audio_format = detect_audio_format(
        audio_bytes,
        saved_audio.get("mime_type")
    )

    st.markdown("### 🔊 Recorded Answer")

    if audio_format:

        st.audio(audio_bytes, format=audio_format)

    else:

        st.warning("Unable to identify audio format.")


# =========================================================
# 10. HEADER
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
# 11. LOAD SUBJECTS
# =========================================================

try:

    available_subjects = get_available_subjects()

except Exception as error:

    st.error(f"Unable to load subjects: {error}")
    st.stop()


if not available_subjects:

    st.error("No subjects are configured.")
    st.stop()


# =========================================================
# 12. SIDEBAR
# =========================================================

with st.sidebar:

    # STUDENT ACCOUNT

    st.markdown("### 👤 Student Account")

    st.write(
        st.session_state.logged_in_user["name"]
    )

    st.caption(
        st.session_state.logged_in_user["email"]
    )

    if st.button("🚪 Logout", key="logout_button"):

        monitor = st.session_state.camera_monitor

        if monitor is not None:

            try:
                monitor.stop()
            except Exception:
                pass

        # Clear student session.

        st.session_state.logged_in_user = None

        st.session_state.current_question = None
        st.session_state.recorded_audio = None
        st.session_state.transcribed_answer = ""
        st.session_state.evaluation_result = None

        st.session_state.camera_monitor = None
        st.session_state.camera_started = False

        st.session_state.adaptive_difficulty = None
        st.session_state.adaptive_feedback = ""
        st.session_state.adaptive_attempt_count = 0
        st.session_state.adaptive_session_key = None

        st.rerun()

    st.divider()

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

    if st.session_state.topics_cache_subject != subject:

        st.session_state.topics_cache_subject = subject
        st.session_state.topics_cache = []

        st.session_state.current_question = None
        st.session_state.recorded_audio = None
        st.session_state.evaluation_result = None
        st.session_state.question_message = ""

        st.session_state.answer_widget_version += 1

        try:

            with st.spinner(
                f"Gemini is generating topics for {subject}..."
            ):

                st.session_state.topics_cache = (
                    get_available_topics(subject)
                )

        except Exception as error:

            st.error(f"Topic generation failed: {error}")

    topics = st.session_state.topics_cache

    if topics:

        topic = st.selectbox(
            "Select Topic",
            topics,
            key=f"topic_select_{subject}"
        )

    else:

        topic = None

        st.warning(
            "No topics available. Check your Gemini API connection."
        )

    difficulty = st.selectbox(
        "Select Difficulty",
        ["Easy", "Medium", "Hard"],
        key="difficulty_select"
    )

    # RESET ADAPTIVE SESSION WHEN CONFIGURATION CHANGES

    current_session_key = (
        f"{subject}||{topic}||{difficulty}"
    )

    if st.session_state.adaptive_session_key != current_session_key:

        st.session_state.adaptive_session_key = current_session_key

        st.session_state.adaptive_difficulty = difficulty
        st.session_state.adaptive_feedback = ""
        st.session_state.adaptive_attempt_count = 0

        st.session_state.current_question = None
        st.session_state.recorded_audio = None
        st.session_state.transcribed_answer = ""
        st.session_state.evaluation_result = None
        st.session_state.question_message = ""

        st.session_state.answer_widget_version += 1

    st.divider()

    st.markdown("### 🤖 AI Question Engine")

    st.success("Gemini AI question generation enabled.")

    st.caption(
        "Questions and topics are generated dynamically."
    )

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

    
# =========================================================
# 13. START CAMERA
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

        st.session_state.viva_paused = False
        st.session_state.viva_pause_reason = ""
        st.session_state.viva_conditions_clear = False

        st.success("Camera monitoring started.")

    except Exception as error:

        st.session_state.camera_started = False

        st.error(f"Unable to start camera: {error}")


# =========================================================
# 14. STOP CAMERA
# =========================================================

if stop_camera:

    monitor = st.session_state.camera_monitor

    if monitor is not None:

        try:
            monitor.stop()
        except Exception:
            pass

    st.session_state.camera_started = False

    if st.session_state.current_question is not None:

        pause_viva("Camera monitoring stopped.")

    st.info("Camera monitoring stopped.")


# =========================================================
# 15. LIVE CAMERA DASHBOARD
# =========================================================

@st.fragment(run_every="1s")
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

    violation_active = results.get(
        "violation_active",
        False
    )

    violation_message = results.get(
        "violation_message",
        ""
    )

    status = results.get(
        "status",
        "Not started"
    )

    if st.session_state.current_question is not None:

        if violation_active:

            pause_viva(
                violation_message or "Proctoring violation detected."
            )

        elif status != "Running":

            pause_viva("Camera monitoring has stopped.")

    if st.session_state.viva_paused:

        if not violation_active and status == "Running":

            st.session_state.viva_conditions_clear = True

        else:

            st.session_state.viva_conditions_clear = False

    if st.session_state.viva_paused:

        st.error(
            f"🚨 VIVA PAUSED\n\n"
            f"{st.session_state.viva_pause_reason}"
        )

        if st.session_state.viva_conditions_clear:

            st.success(
                "Camera conditions are normal. "
                "You can resume your viva."
            )

            if st.button(
                "▶️ Resume Viva",
                key="resume_viva_button"
            ):

                latest_results = monitor.get_results()

                if (
                    latest_results.get("status") == "Running"
                    and not latest_results.get("violation_active", False)
                    and latest_results.get("current_face_count", 0) == 1
                    and monitor.is_face_detected(max_age_seconds=3)
                ):

                    st.session_state.viva_paused = False
                    st.session_state.viva_pause_reason = ""
                    st.session_state.viva_conditions_clear = False

                    st.rerun(scope="app")

                else:

                    st.error(
                        "Camera conditions are not normal yet."
                    )

        else:

            st.warning(
                "Please correct the camera conditions before resuming."
            )

    total_frames = results.get("total_frames", 0)

    face_frames = results.get(
        "face_detected_frames",
        0
    )

    face_count = results.get(
        "current_face_count",
        0
    )

    head_pose = results.get(
        "current_head_pose",
        "Not detected"
    )

    multiple_face_frames = results.get(
        "multiple_face_frames",
        0
    )

    max_faces_seen = results.get(
        "max_faces_seen",
        0
    )

    error_message = results.get(
        "error_message",
        ""
    )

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
                    width="stretch"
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

        c7.metric(
            "Multiple-Face Frames",
            multiple_face_frames
        )

        c8.metric(
            "Maximum Faces Seen",
            max_faces_seen
        )

        if error_message:

            st.error(f"Camera error: {error_message}")

        elif status != "Running":

            st.warning("Camera is not running.")

        elif face_count == 0:

            st.warning("No face detected.")

        elif face_count > 1:

            st.error("Multiple faces detected.")

        elif head_pose != "Looking Forward":

            st.warning(f"Head direction: {head_pose}")

        else:

            st.success("Proctoring conditions normal.")

    st.divider()


display_camera_statistics()


# =========================================================
# 16. VIVA WORKSPACE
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
            Get fresh questions using Gemini
        </div>
    </div>
    """)

with col3:

    st.html("""
    <div class="dashboard-card">
        <div class="card-label">PERFORMANCE ANALYSIS</div>
        <div class="card-value">📊 Improve</div>
        <div class="card-description">
            Review answers and feedback
        </div>
    </div>
    """)


# =========================================================
# 17. GENERATE VIVA QUESTION
# =========================================================

st.html("""
<div class="section-heading">
    📝 Start Your Viva
</div>
""")

if st.button(
    "🎯 Generate Viva Question",
    key="generate_question_button",
    disabled=(topic is None or is_viva_paused())
):

    monitor = st.session_state.camera_monitor

    if monitor is None or not st.session_state.camera_started:

        st.error(
            "Start camera monitoring before beginning the quiz."
        )

    else:

        try:

            results = monitor.get_results()

            face_count = results.get(
                "current_face_count",
                0
            )

            status = results.get(
                "status",
                "Not started"
            )

            if results.get("violation_active", False):

                pause_viva(
                    results.get(
                        "violation_message",
                        "Proctoring violation detected."
                    )
                )

                st.error("Question generation blocked.")

            elif status != "Running":

                st.error("Camera is not running.")

            elif face_count != 1:

                st.warning("Exactly one face must be visible.")

            elif not monitor.is_face_detected(max_age_seconds=3):

                st.warning("Face verification failed.")

            else:

                current_difficulty = (
                    st.session_state.adaptive_difficulty
                    or difficulty
                )

                history_key = (
                    f"{subject}||{topic}||{current_difficulty}"
                )

                if history_key not in st.session_state.generated_question_history:

                    st.session_state.generated_question_history[
                        history_key
                    ] = []

                previous_questions = (
                    st.session_state.generated_question_history[
                        history_key
                    ]
                )

                with st.spinner(
                    f"Generating a fresh {current_difficulty} difficulty question..."
                ):

                    question_data = generate_ai_question(
                        subject=subject,
                        topic=topic,
                        difficulty=current_difficulty,
                        previous_questions=previous_questions
                    )

                if not question_data:

                    st.error(
                        "Gemini did not return a valid question."
                    )

                elif not question_data.get("expected_answer"):

                    st.error(
                        "Gemini did not provide an expected answer. "
                        "Please generate another question."
                    )

                else:

                    new_question = question_data["question"]

                    previous_questions.append(new_question)

                    st.session_state.current_question = question_data

                    st.session_state.recorded_audio = None
                    st.session_state.transcribed_answer = ""
                    st.session_state.evaluation_result = None

                    st.session_state.answer_widget_version += 1

                    st.session_state.question_source = "Gemini AI"

                    st.session_state.question_message = (
                        f"Fresh {current_difficulty} difficulty "
                        f"question generated successfully!"
                    )

                    st.rerun()

        except Exception as error:

            st.error(
                f"Gemini question generation failed: {error}"
            )


if st.session_state.question_message:

    st.success(st.session_state.question_message)


# =========================================================
# 18. DISPLAY QUESTION
# =========================================================

question_data = st.session_state.current_question

if question_data:

    refresh_proctoring_state()

    question_text = question_data.get(
        "question",
        "Question unavailable."
    )

    question_difficulty = question_data.get(
        "difficulty",
        "Not specified"
    )

    question_topic = question_data.get(
        "topic",
        "Not specified"
    )

    st.html("""
    <div class="section-heading">
        📌 Your Question
    </div>
    """)

    safe_question = html.escape(str(question_text))

    st.html(f"""
    <div class="question-card">
        <div class="question-label">
            VIVA QUESTION
        </div>
        <div class="question-text">
            {safe_question}
        </div>
    </div>
    """)

    c1, c2 = st.columns(2)

    c1.info(f"Topic: {question_topic}")
    c2.info(f"Difficulty: {question_difficulty}")

    st.caption("Question generated using Gemini AI.")

    st.divider()


    # =====================================================
    # 19. RECORD ANSWER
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

            face_count = results.get(
                "current_face_count",
                0
            )

            multiple_faces_detected = face_count > 1

            face_verified = (
                results.get("status") == "Running"
                and face_count == 1
                and not results.get("violation_active", False)
                and monitor.is_face_detected(max_age_seconds=3)
            )

        except Exception:

            face_verified = False

    if is_viva_paused():

        st.error(
            "🚨 Recording blocked. Your viva is paused."
        )

    elif multiple_faces_detected:

        st.error(
            "Recording blocked: multiple faces detected."
        )

    elif face_verified:

        audio_data = mic_recorder(
            start_prompt="🔴 Start Recording",
            stop_prompt="⏹️ Stop Recording",
            just_once=True,
            format="wav",
            key="viva_mic_recorder"
        )

        if audio_data:

            audio_bytes = audio_data.get("bytes")

            if audio_bytes:

                valid, reason = check_proctoring()

                if valid:

                    st.session_state.recorded_audio = audio_data

                    st.success("Audio recorded successfully!")

                else:

                    pause_viva(reason)

                    st.error(
                        "Recording rejected because "
                        "a proctoring violation occurred."
                    )

            else:

                st.error(
                    "No audio data received. Record again."
                )

    else:

        st.warning(
            "Recording requires an active camera "
            "and exactly one recently detected face."
        )

    display_recorded_audio()

    st.divider()


    # =====================================================
    # 20. SPEECH TO TEXT
    # =====================================================

    st.html("""
    <div class="section-heading">
        🗣️ Speech-to-Text
    </div>
    """)

    if st.button(
        "Convert Speech to Text",
        key="transcribe_button",
        disabled=is_viva_paused()
    ):

        valid, reason = check_proctoring()

        if not valid:

            pause_viva(reason)

            st.error("Transcription blocked: " + reason)

            st.rerun()

        elif not st.session_state.recorded_audio:

            st.warning("Record your answer first.")

        else:

            try:

                audio_bytes = (
                    st.session_state.recorded_audio.get("bytes")
                )

                with st.spinner("Transcribing your answer..."):

                    transcript = transcribe_audio(audio_bytes)

                if not isinstance(transcript, str):

                    transcript = str(transcript)

                transcript = transcript.strip()

                if not transcript:

                    st.warning(
                        "Whisper could not recognise speech. "
                        "Please record again in a quiet environment."
                    )

                else:

                    st.session_state.transcribed_answer = transcript

                    answer_widget_key = get_answer_widget_key()

                    st.session_state[answer_widget_key] = transcript

                    st.session_state.evaluation_result = None

                    st.rerun()

            except Exception as error:

                st.error(
                    f"Transcription failed: {error}"
                )


    # =====================================================
    # 21. ANSWER INPUT
    # =====================================================

    st.html("""
    <div class="section-heading">
        ✍️ Your Answer
    </div>
    """)

    answer_widget_key = get_answer_widget_key()

    st.text_area(
        "Type or edit your answer:",
        key=answer_widget_key,
        height=150,
        disabled=is_viva_paused()
    )


    # =====================================================
    # 22. EVALUATE ANSWER
    # =====================================================

    st.html("""
    <div class="section-heading">
        📊 Answer Evaluation
    </div>
    """)

    if st.button(
        "✅ Evaluate My Answer",
        key="evaluate_button",
        disabled=is_viva_paused()
    ):

        valid, reason = check_proctoring()

        if not valid:

            pause_viva(reason)

            st.error("Evaluation blocked: " + reason)

            st.rerun()

        else:

            answer = st.session_state[
                answer_widget_key
            ].strip()

            if not answer:

                st.warning("Please enter your answer.")

            else:

                expected_answer = question_data.get(
                    "expected_answer",
                    ""
                )

                if not expected_answer:

                    st.error(
                        "Expected answer is missing. "
                        "Please generate another question."
                    )

                else:

                    try:

                        with st.spinner(
                            "Your answer is being evaluated..."
                        ):

                            trained_result = evaluate_trained_answer(
                                expected_answer,
                                answer
                            )

                            concept_feedback = generate_concept_feedback(
                                expected_answer,
                                answer
                            )

                        score = float(
                            trained_result.get("score", 0)
                        )

                        actual_difficulty = question_data.get(
                            "difficulty",
                            difficulty
                        )

                        next_difficulty, adaptive_message = (
                            get_next_difficulty(
                                score,
                                actual_difficulty
                            )
                        )

                        semantic_similarity = float(
                            trained_result.get(
                                "semantic_similarity",
                                0
                            )
                        )

                        word_overlap = float(
                            trained_result.get(
                                "word_overlap",
                                0
                            )
                        )

                        evaluation = {

                            "score": round(
                                max(0, min(100, score)),
                                2
                            ),

                            "semantic_similarity": round(
                                max(
                                    0,
                                    min(100, semantic_similarity)
                                ),
                                2
                            ),

                            "word_overlap": round(
                                max(0, min(100, word_overlap)),
                                2
                            ),

                            "status": trained_result.get(
                                "status",
                                "Evaluated successfully"
                            ),

                            "feedback": (
                                "Your answer has been evaluated "
                                "using the trained VivaAI scoring model. "
                                "The model estimates answer quality using "
                                "semantic similarity, word overlap and "
                                "patterns learned from training data. "
                                "This score does not independently "
                                "verify factual correctness."
                            ),

                            "correct_concepts": concept_feedback.get(
                                "correct_concepts",
                                []
                            ),

                            "missing_concepts": concept_feedback.get(
                                "missing_concepts",
                                []
                            ),

                            "improvement_suggestions": concept_feedback.get(
                                "improvement_suggestions",
                                "No suggestions available."
                            ),

                            "next_difficulty": next_difficulty,

                            "adaptive_feedback": adaptive_message

                        }

                        # SAVE EVALUATION FOR THE LOGGED-IN STUDENT

                        evaluation_id = save_evaluation(
                            subject=subject,
                            topic=topic,
                            difficulty=actual_difficulty,
                            question=question_data.get("question", ""),
                            student_answer=answer,
                            expected_answer=expected_answer,
                            evaluation=evaluation,
                            user_id=st.session_state.logged_in_user["id"]
                        )

                        evaluation["database_id"] = evaluation_id

                        evaluation["saved_to_database"] = True

                        # UPDATE ADAPTIVE SESSION

                        st.session_state.adaptive_difficulty = (
                            next_difficulty
                        )

                        st.session_state.adaptive_feedback = (
                            adaptive_message
                        )

                        st.session_state.adaptive_attempt_count += 1

                        st.session_state.evaluation_result = evaluation

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Evaluation failed: {error}"
                        )


    # =====================================================
    # 23. EVALUATION REPORT
    # =====================================================

    evaluation = st.session_state.evaluation_result

    if evaluation:

        st.html("""
        <div class="section-heading">
            📋 Evaluation Report
        </div>
        """)

        if evaluation.get("saved_to_database", False):

            st.success(
                "✓ Evaluation saved successfully to student history."
            )

        score = evaluation.get("score", 0)

        semantic_similarity = evaluation.get(
            "semantic_similarity",
            0
        )

        word_overlap = evaluation.get(
            "word_overlap",
            0
        )

        feedback = evaluation.get(
            "feedback",
            "No feedback available."
        )

        status = evaluation.get(
            "status",
            "Evaluated successfully"
        )

        st.markdown("### 🎯 Your Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric("Overall Score", f"{score}/100")

        c2.metric(
            "Semantic Similarity",
            f"{semantic_similarity}%"
        )

        c3.metric(
            "Word Overlap",
            f"{word_overlap}%"
        )

        st.progress(
            max(0.0, min(1.0, float(score) / 100))
        )

        st.divider()

        st.markdown("### 🧠 Adaptive AI Viva")

        st.info(
            evaluation.get(
                "adaptive_feedback",
                "Adaptive feedback unavailable."
            )
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Next Question Difficulty",
            evaluation.get(
                "next_difficulty",
                "Not available"
            )
        )

        c2.metric(
            "Questions Evaluated",
            st.session_state.adaptive_attempt_count
        )

        st.caption(
            "VivaAI adjusts the difficulty of your next question "
            "based on your previous answer."
        )

        st.divider()

        st.markdown("### 🧠 Answer Analysis")

        st.write(
            f"**Semantic Similarity:** {semantic_similarity}%"
        )

        st.caption(
            "Measures how closely the meaning of your answer "
            "resembles the expected answer."
        )

        st.write(
            f"**Word Overlap:** {word_overlap}%"
        )

        st.caption(
            "Measures word-level overlap between your answer "
            "and the expected answer."
        )

        st.write(f"**Evaluation Status:** {status}")

        st.divider()

        st.markdown("### 💡 AI Feedback")

        st.info(feedback)

        st.markdown("### ✅ Correct Concepts")

        for concept in evaluation.get("correct_concepts", []):

            st.write(f"✓ {concept}")

        st.markdown("### ❌ Missing Concepts")

        for concept in evaluation.get("missing_concepts", []):

            st.write(f"• {concept}")

        st.markdown("### 🎯 Improvement Suggestions")

        st.success(
            evaluation.get(
                "improvement_suggestions",
                "No suggestions available."
            )
        )

        expected_answer = question_data.get(
            "expected_answer",
            ""
        )

        if expected_answer:

            with st.expander("📖 View Expected Answer"):

                st.write(expected_answer)

        st.caption(
            "Note: The trained scoring model is experimental. "
            "Concept feedback uses dictionary-based keyword matching. "
            "Neither independently verifies factual correctness."
        )

        st.divider()

        if st.button(
            "🔄 Start Another Question",
            key="new_question_button"
        ):

            # Preserve adaptive progress.

            st.session_state.current_question = None
            st.session_state.recorded_audio = None
            st.session_state.transcribed_answer = ""
            st.session_state

            st.session_state.evaluation_result = None
            st.session_state.question_message = ""
            st.session_state.answer_widget_version += 1

            st.rerun()


# =========================================================
# 24. STUDENT PERFORMANCE HISTORY
# =========================================================

st.markdown("---")
st.markdown('<div class="section-heading">📈 Your Performance Dashboard</div>', unsafe_allow_html=True)

current_user_id = st.session_state.logged_in_user["id"]

try:
    history = get_evaluation_history(limit=100, user_id=current_user_id)
    summary = get_performance_summary(user_id=current_user_id)

    # Convert database rows into dictionaries for reliable display.
    history_rows = []
    for item in (history or []):
        try:
            history_rows.append(dict(item))
        except Exception:
            history_rows.append(item)

    summary_data = dict(summary) if summary is not None else {}

    # Support common summary key names without assuming a single DB schema.
    total_attempts = (
        summary_data.get("total_attempts")
        or summary_data.get("total_evaluations")
        or summary_data.get("total")
        or len(history_rows)
    )
    average_score = (
        summary_data.get("average_score")
        or summary_data.get("avg_score")
        or 0
    )
    best_score = (
        summary_data.get("best_score")
        or summary_data.get("highest_score")
        or 0
    )

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total Evaluations", total_attempts)
    metric2.metric("Average Score", f"{float(average_score):.1f}/100")
    metric3.metric("Best Score", f"{float(best_score):.1f}/100")

    if history_rows:
        st.markdown("### Recent Viva Attempts")
        # Display only useful columns that actually exist in the returned records.
        preferred_columns = [
            "created_at", "date", "subject", "topic", "difficulty",
            "score", "question"
        ]
        available_columns = [
            column for column in preferred_columns
            if any(column in row for row in history_rows if isinstance(row, dict))
        ]
        if not available_columns:
            available_columns = list(history_rows[0].keys()) if isinstance(history_rows[0], dict) else []

        display_rows = [
            {column: row.get(column, "") for column in available_columns}
            for row in history_rows
            if isinstance(row, dict)
        ]

        if display_rows:
            st.dataframe(display_rows, use_container_width=True, hide_index=True)

        # Draw a simple score trend if score values are available.
        score_values = []
        for row in history_rows:
            if isinstance(row, dict) and row.get("score") is not None:
                try:
                    score_values.append(float(row["score"]))
                except (TypeError, ValueError):
                    pass

        if score_values:
            st.markdown("### Score Trend")
            st.line_chart(score_values)

    else:
        st.info("Your evaluation history will appear here after you complete your first viva.")

except Exception as error:
    st.warning(f"Unable to load performance history: {error}")


# =========================================================
# 25. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <div class="footer-title">VivaAI</div>
    <div>AI-Powered Mock Viva and Interview Evaluator</div>
    <div style="font-size:12px;margin-top:8px;">
        Practice smarter. Improve continuously.
    </div>
</div>
""", unsafe_allow_html=True)
