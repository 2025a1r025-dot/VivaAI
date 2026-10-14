import cv2
import threading
import time
import numpy as np
import mediapipe as mp


class CameraMonitor:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index

        self.running = False
        self.thread = None
        self.cap = None

        self.lock = threading.Lock()

        self.status = "Not started"
        self.error_message = ""

        # Face visibility statistics
        self.face_detected_frames = 0
        self.no_face_frames = 0
        self.total_frames = 0
        self.face_visibility_percent = 0.0
        self.last_face_detected_at = None

        # Multiple-face statistics
        self.multiple_face_frames = 0
        self.current_face_count = 0
        self.max_faces_seen = 0

        # Head-pose statistics
        self.current_head_pose = "Not detected"

        # Latest camera frame
        self.latest_frame = None

        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils

        self.face_mesh = None

    def start(self):
        """Start camera monitoring in a background thread."""

        with self.lock:
            if self.running:
                return

            self.running = True
            self.status = "Starting"
            self.error_message = ""

            self.face_detected_frames = 0
            self.no_face_frames = 0
            self.total_frames = 0
            self.face_visibility_percent = 0.0
            self.last_face_detected_at = None

            self.multiple_face_frames = 0
            self.current_face_count = 0
            self.max_faces_seen = 0
            self.current_head_pose = "Not detected"

            self.latest_frame = None

        self.thread = threading.Thread(
            target=self._monitor_camera,
            daemon=True
        )

        self.thread.start()

    def _estimate_head_pose(self, landmarks, frame_width, frame_height):
        """
        Estimate approximate head direction using facial landmarks
        and OpenCV solvePnP.
        """

        # Selected MediaPipe facial landmark indices
        landmark_indices = [1, 152, 33, 263, 61, 291]

        image_points = []

        for index in landmark_indices:
            landmark = landmarks.landmark[index]

            x = landmark.x * frame_width
            y = landmark.y * frame_height

            image_points.append([x, y])

        image_points = np.array(
            image_points,
            dtype=np.float64
        )

        # Approximate 3D facial reference points.
        # These provide a rough pose estimate, not a facial measurement.
        model_points = np.array(
            [
                [0.0, 0.0, 0.0],          # Nose tip
                [0.0, -63.6, -12.5],      # Chin
                [-43.3, 32.7, -26.0],     # Left eye outer corner
                [43.3, 32.7, -26.0],      # Right eye outer corner
                [-28.9, -28.9, -24.1],    # Left mouth corner
                [28.9, -28.9, -24.1],     # Right mouth corner
            ],
            dtype=np.float64
        )

        focal_length = float(frame_width)

        camera_matrix = np.array(
            [
                [focal_length, 0, frame_width / 2],
                [0, focal_length, frame_height / 2],
                [0, 0, 1],
            ],
            dtype=np.float64
        )

        distortion_coefficients = np.zeros(
            (4, 1),
            dtype=np.float64
        )

        success, rotation_vector, translation_vector = (
            cv2.solvePnP(
                model_points,
                image_points,
                camera_matrix,
                distortion_coefficients,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        )

        if not success:
            return "Pose unavailable"

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch = float(angles[0])
        yaw = float(angles[1])

        # These thresholds are approximate and may need calibration.
        if yaw < -15:
            return "Looking Left"

        if yaw > 15:
            return "Looking Right"

        if pitch < -15:
            return "Looking Up"

        if pitch > 15:
            return "Looking Down"

        return "Looking Forward"

    def _monitor_camera(self):
        """Capture frames, detect faces and estimate head direction."""

        camera = None
        face_mesh = None

        try:
            camera = cv2.VideoCapture(
                self.camera_index,
                cv2.CAP_AVFOUNDATION
            )

            if not camera.isOpened():
                camera.release()

                camera = cv2.VideoCapture(
                    self.camera_index
                )

            if not camera.isOpened():
                raise RuntimeError(
                    "Could not open the camera. Check macOS camera "
                    "permissions and close other apps using the camera."
                )

            # Allow MediaPipe to track multiple faces.
            face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=3,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            with self.lock:
                self.cap = camera
                self.face_mesh = face_mesh
                self.status = "Running"

            while self.running:

                success, frame = camera.read()

                if not success or frame is None:
                    time.sleep(0.1)
                    continue

                # Mirror the camera preview.
                frame = cv2.flip(frame, 1)

                # Resize for better performance.
                height, width = frame.shape[:2]

                if width > 640:
                    new_height = int(height * 640 / width)

                    frame = cv2.resize(
                        frame,
                        (640, new_height)
                    )

                    height, width = frame.shape[:2]

                # Convert BGR to RGB for MediaPipe.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = face_mesh.process(rgb_frame)

                faces = results.multi_face_landmarks or []
                face_count = len(faces)

                current_time = time.time()
                head_pose = "Not detected"

                # Process each detected face.
                for face_number, landmarks in enumerate(faces):

                    # Draw the facial landmark mesh.
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=landmarks,
                        connections=(
                            self.mp_face_mesh.FACEMESH_TESSELATION
                        ),
                        landmark_drawing_spec=None,
                        connection_drawing_spec=(
                            self.mp_drawing.DrawingSpec(
                                color=(0, 255, 0),
                                thickness=1,
                                circle_radius=1
                            )
                        )
                    )

                    # Estimate the head direction.
                    try:
                        pose = self._estimate_head_pose(
                            landmarks,
                            width,
                            height
                        )
                    except (ValueError, cv2.error, IndexError):
                        pose = "Pose unavailable"

                    if face_number == 0:
                        head_pose = pose

                    # Label each detected face.
                    nose = landmarks.landmark[1]

                    nose_x = int(nose.x * width)
                    nose_y = int(nose.y * height)

                    cv2.putText(
                        frame,
                        f"Face {face_number + 1}: {pose}",
                        (max(10, nose_x - 100), max(55, nose_y - 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2
                    )

                # Display face count.
                cv2.putText(
                    frame,
                    f"Faces detected: {face_count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if face_count else (0, 0, 255),
                    2
                )

                # Display a multiple-face alert.
                if face_count > 1:
                    cv2.putText(
                        frame,
                        "MULTIPLE FACES DETECTED",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                # Display the primary face's estimated pose.
                if face_count > 0:
                    cv2.putText(
                        frame,
                        f"Head pose: {head_pose}",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                # Update monitoring statistics safely.
                with self.lock:
                    self.total_frames += 1

                    self.current_face_count = face_count
                    self.current_head_pose = head_pose

                    if face_count > 0:
                        self.face_detected_frames += 1
                        self.last_face_detected_at = current_time
                    else:
                        self.no_face_frames += 1

                    if face_count > 1:
                        self.multiple_face_frames += 1

                    self.max_faces_seen = max(
                        self.max_faces_seen,
                        face_count
                    )

                    self.face_visibility_percent = (
                        self.face_detected_frames
                        / self.total_frames
                    ) * 100

                    # Save the processed frame for the dashboard.
                    self.latest_frame = frame.copy()

                time.sleep(0.02)

        except Exception as error:
            with self.lock:
                self.error_message = str(error)
                self.status = "Error"

        finally:
            if camera is not None:
                camera.release()

            if face_mesh is not None:
                face_mesh.close()

            with self.lock:
                self.cap = None
                self.face_mesh = None
                self.running = False

                if self.status != "Error":
                    self.status = "Stopped"

    def stop(self):
        """Stop monitoring and return the final statistics."""

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=3)

        with self.lock:
            return self._get_results_unlocked()

    def get_results(self):
        """Return a snapshot of the monitoring statistics."""

        with self.lock:
            return self._get_results_unlocked()

    def _get_results_unlocked(self):
        return {
            "status": self.status,
            "error_message": self.error_message,
            "face_detected_frames": self.face_detected_frames,
            "no_face_frames": self.no_face_frames,
            "total_frames": self.total_frames,
            "face_visibility_percent": (
                self.face_visibility_percent
            ),
            "last_face_detected_at": (
                self.last_face_detected_at
            ),
            "current_face_count": self.current_face_count,
            "multiple_face_frames": self.multiple_face_frames,
            "max_faces_seen": self.max_faces_seen,
            "current_head_pose": self.current_head_pose,
        }

    def is_face_detected(self, max_age_seconds=3):
        """Check whether a face was detected recently."""

        with self.lock:
            if not self.running:
                return False

            if self.status != "Running":
                return False

            if self.last_face_detected_at is None:
                return False

            return (
                time.time() - self.last_face_detected_at
            ) <= max_age_seconds

    def get_latest_frame(self):
        """Return a copy of the latest processed camera frame."""

        with self.lock:
            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()