# CRITICAL: Set environment variables BEFORE any TensorFlow/MediaPipe imports
import os

# Load OPENAI_API_KEY (and any other secrets) from a local .env file, if present.
# .env is gitignored - see .env.example for the template.
from dotenv import load_dotenv
load_dotenv()

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TF warnings

from flask import Flask, render_template, Response, request, jsonify, session, redirect, url_for
import cv2
import threading
import time
import sys
import traceback
import logging
import uuid
import numpy as np

# Set up logging
logging.basicConfig(level=logging.DEBUG, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                   handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

# Import attempt with error handling
try:
    from pose_estimation.estimation import PoseEstimator
    # NEW: Import Exercise Engine
    from exercises.engine import ExerciseEngine
    from exercises.loader import get_available_exercises, get_exercise_info
    from exercises.encouragement import EncouragementCoach
    from voice import profiles as voice_profiles
    from exercises.base_exercise import BilateralExercise
    from utils.draw_text_with_background import draw_text_with_background
    from face_estimation.face_tracker import FaceTracker
    from db.rep_logger import RepCSVLogger
    logger.info("Successfully imported pose estimation modules")
except ImportError as e:
    logger.error(f"Failed to import required modules: {e}")
    traceback.print_exc()
    sys.exit(1)

# Try to import WorkoutLogger with fallback
try:
    from db.workout_logger import WorkoutLogger
    workout_logger = WorkoutLogger()
    logger.info("Successfully initialized workout logger")
except ImportError:
    logger.warning("WorkoutLogger import failed, creating dummy class")
    
    class DummyWorkoutLogger:
        def __init__(self):
            pass
        def log_workout(self, *args, **kwargs):
            return {}
        def get_recent_workouts(self, *args, **kwargs):
            return []
        def get_weekly_stats(self, *args, **kwargs):
            return {}
        def get_exercise_distribution(self, *args, **kwargs):
            return {}
        def get_user_stats(self, *args, **kwargs):
            return {'total_workouts': 0, 'total_exercises': 0, 'streak_days': 0}
    
    workout_logger = DummyWorkoutLogger()

logger.info("Setting up Flask application")
app = Flask(__name__)
app.secret_key = 'fitness_trainer_secret_key'  # Required for sessions

# Global variables
camera = None
output_frame = None
latest_raw_frame = None
latest_pose_landmarks = None
lock = threading.Lock()
frame_lock = threading.Lock()

# Face tracking panel
_face_tracker = None
_face_tracker_lock = threading.Lock()
_facial_status = {}
exercise_running = False
exercise_engine = ExerciseEngine()  # NEW: Global exercise engine
encouragement_coach = EncouragementCoach(voice_profiles.script_lines)  # fatigue-aware encouragement
current_exercise_type = None
exercise_goal = 0
sets_completed = 0
sets_goal = 0
workout_start_time = None

# Per-rep CSV logging (opened on Start Workout, closed on Stop / completion)
rep_csv_logger = None
DEFAULT_CSV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'workout_logs')

# EMG link: when each rep of the current workout was counted, and which rep CSV
# the EMG recording belongs to (None when CSV recording is off)
rep_events = []
workout_csv_path = None

# Every encouragement line played during the workout, with the voice condition,
# saved next to the rep CSV as <same name>_encouragement.csv
ENCOURAGEMENT_CSV_FIELDS = [
    'unix_ms', 'time', 'set', 'rep', 'remaining', 'state', 'phrase_id', 'text', 'reason',
    'condition', 'voice', 'audio_file', 'fatigue_score', 'fatigue_level', 'velocity_ratio',
]
encouragement_csv_path = None
encouragement_csv_lock = threading.Lock()


def _log_encouragement(event):
    """EncouragementCoach.on_fire: record which line was played, in which voice and why."""
    voice = voice_profiles.resolve_voice()
    clip = voice_profiles.clip_path(voice['target'], event['phrase_id']) if voice['target'] else None
    row = {
        **event,
        'set': event.get('set_number'),
        'time': time.strftime('%H:%M:%S', time.localtime(event['unix_ms'] / 1000)),
        'condition': voice['condition'],
        'voice': voice['label'],
        'audio_file': os.path.relpath(clip, voice_profiles.PROFILES_DIR) if clip else '(browser speech fallback)',
    }
    path = encouragement_csv_path
    if path is None:
        return
    import csv
    with encouragement_csv_lock:
        new_file = not os.path.exists(path)
        with open(path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=ENCOURAGEMENT_CSV_FIELDS, extrasaction='ignore')
            if new_file:
                writer.writeheader()
            writer.writerow(row)


encouragement_coach.on_fire = _log_encouragement


def _encouragement_audio_url(phrase_id):
    """URL of the active condition's clip for a script line, or None if it isn't generated."""
    voice = voice_profiles.resolve_voice()
    if not phrase_id or not voice['target']:
        return None
    clip = voice_profiles.clip_path(voice['target'], phrase_id)
    if not clip:
        return None
    return f"/api/voice/clip/{voice['target']}/{phrase_id}?v={int(os.path.getmtime(clip))}"


def _close_rep_csv_logger():
    """Flush and release the active per-rep CSV logger, if any."""
    global rep_csv_logger
    if rep_csv_logger is not None:
        try:
            rep_csv_logger.close()
        except Exception:
            pass
        rep_csv_logger = None

# FPS tracking
fps_counter = 0
fps_start_time = time.time()
current_fps = 0

# Video analysis storage
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
video_analyses = {}  # Store ongoing video analyses

# Video upload limits
MAX_VIDEO_SIZE_MB = 50  # Max 50MB video
MAX_VIDEO_DURATION_SEC = 120  # Max 2 minutes

_camera_init_lock = threading.Lock()


def _encode_placeholder_frame(message: str, size=(640, 480)) -> bytes:
    """JPEG bytes for streams when the camera is unavailable."""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (36, 32, 48)
    for i, line in enumerate(message.split("\n")[:4]):
        cv2.putText(
            img, line, (24, 80 + i * 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 230), 2,
        )
    ret, buffer = cv2.imencode('.jpg', img)
    if not ret:
        return b''
    return buffer.tobytes()


def initialize_camera(force_retry: bool = False) -> bool:
    """
    Open webcam once (thread-safe). Tries several backends and device indices.
    Returns True if a frame can be read.
    """
    global camera
    with _camera_init_lock:
        if not force_retry and camera is not None and camera.isOpened():
            return True
        if camera is not None:
            try:
                camera.release()
            except Exception:
                pass
            camera = None

        attempts = [
            (0, cv2.CAP_DSHOW),
            (0, cv2.CAP_MSMF),
            (0, cv2.CAP_ANY),
            (1, cv2.CAP_DSHOW),
            (1, cv2.CAP_ANY),
        ]
        last_error = "no device found"

        for index, backend in attempts:
            cap = None
            try:
                print(f"[INFO] Trying camera index {index}, backend {backend}...")
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    last_error = f"index {index} backend {backend} not opened"
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # Warm-up reads — first frames are often black on Windows
                for _ in range(5):
                    cap.read()
                    time.sleep(0.05)
                success, test_frame = cap.read()
                if not success or test_frame is None:
                    last_error = f"index {index} could not read frame"
                    cap.release()
                    continue
                camera = cap
                print(f"[INFO] Camera ready (index {index}, backend {backend}).")
                return True
            except Exception as e:
                last_error = str(e)
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        print(f"[ERROR] Failed to initialize camera: {last_error}")
        camera = None
        return False


def read_camera_frame():
    """Thread-safe camera read. Returns (success, frame)."""
    global camera
    if camera is None or not camera.isOpened():
        if not initialize_camera():
            return False, None
    with lock:
        if camera is None:
            return False, None
        return camera.read()


def release_camera():
    global camera, latest_raw_frame
    with _camera_init_lock:
        if camera is not None:
            try:
                camera.release()
            except Exception:
                pass
            camera = None
    with frame_lock:
        latest_raw_frame = None

# Global pose estimator - ONLY ONE instance, created lazily when needed
_pose_estimator = None
_pose_estimator_lock = threading.Lock()

def get_pose_estimator():
    """Get or create the single PoseEstimator instance"""
    global _pose_estimator
    with _pose_estimator_lock:
        if _pose_estimator is None:
            _pose_estimator = PoseEstimator()
        return _pose_estimator


def get_face_tracker():
    """Get or create the FaceTracker instance."""
    global _face_tracker
    with _face_tracker_lock:
        if _face_tracker is None:
            _face_tracker = FaceTracker()
        return _face_tracker


def generate_frames():
    global output_frame, lock, exercise_running, exercise_engine
    global exercise_goal, sets_completed, sets_goal
    global fps_counter, fps_start_time, current_fps, latest_raw_frame, latest_pose_landmarks
    global rep_csv_logger

    # NO PoseEstimator here - only create when exercise starts
    pose_estimator = None

    placeholder = _encode_placeholder_frame(
        "Camera unavailable\nClose other apps using the webcam\nClick Start Cameras again"
    )
    last_init_attempt = 0.0

    while True:
        success, frame = read_camera_frame()
        if not success or frame is None:
            now = time.time()
            if now - last_init_attempt > 2.0:
                initialize_camera(force_retry=True)
                last_init_attempt = now
            if placeholder:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + placeholder + b'\r\n')
            time.sleep(0.2)
            continue

        with frame_lock:
            latest_raw_frame = frame.copy()

        # FPS calculation
        fps_counter += 1
        elapsed = time.time() - fps_start_time
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_counter = 0
            fps_start_time = time.time()

        # Pose estimation (also feeds face panel head tracking when idle)
        if pose_estimator is None:
            pose_estimator = get_pose_estimator()
        pose_exercise = (
            exercise_engine.exercise_name
            if exercise_running and exercise_engine.exercise
            else "squat"
        )
        results = pose_estimator.estimate_pose(frame, pose_exercise)
        if results.pose_landmarks:
            with frame_lock:
                latest_pose_landmarks = results.pose_landmarks.landmark

        # Only process exercise logic when a workout is running
        if exercise_running and exercise_engine.exercise:
            if results.pose_landmarks:
                # NEW: Use Exercise Engine to process frame with facial status
                result = exercise_engine.process_frame(frame, results.pose_landmarks.landmark, _facial_status)

                if result["success"]:
                    # Record the rep that was just counted to the CSV file
                    rep_record = result.get("rep_completed")
                    if rep_record:
                        rep_events.append({
                            'unix_ms': int(time.time() * 1000),
                            'set': sets_completed + 1,
                            'rep': exercise_engine.get_counter(),
                            'side': rep_record.get('side', 'both'),
                        })
                    if rep_record and rep_csv_logger is not None:
                        try:
                            rep_csv_logger.log_rep(
                                set_number=sets_completed + 1,
                                rep_in_set=exercise_engine.get_counter(),
                                metrics=rep_record,
                                angles=rep_record.get("angles") or result.get("angles", {}),
                                form_score=result.get("form_score"),
                            )
                        except Exception as e:
                            logger.warning(f"Rep CSV log failed: {e}")

                    # Draw status overlay
                    exercise_engine.draw_status_overlay(frame, exercise_goal, sets_goal, sets_completed)

                    # Draw Form Score
                    exercise_engine.draw_form_score(frame)
                    exercise_engine.draw_fatigue_overlay(frame)

                    # Check if rep goal is reached for current set
                    current_counter = exercise_engine.get_counter()
                    if current_counter >= exercise_goal:
                        sets_completed += 1
                        finished = exercise_engine.get_status()  # before reset() clears the fatigue data
                        encouragement_coach.on_set_complete(
                            set_number=sets_completed,
                            reps=current_counter,
                            fatigue_score=finished.get('fatigue_score', 100),
                            fatigue_level=finished.get('fatigue_level', 'fresh'),
                        )
                        exercise_engine.reset()

                        # Check if all sets are completed
                        if sets_completed >= sets_goal:
                            exercise_running = False
                            _close_rep_csv_logger()
                            # Final form score display
                            avg_score = exercise_engine.exercise.avg_form_score if exercise_engine.exercise else 0
                            draw_text_with_background(frame, f"WORKOUT COMPLETE! Avg Score: {avg_score}", 
                                                    (frame.shape[1]//2 - 200, frame.shape[0]//2),
                                                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), (0, 200, 0), 2)
                        else:
                            draw_text_with_background(frame, f"SET {sets_completed} COMPLETE! Rest for 30 sec", 
                                                    (frame.shape[1]//2 - 200, frame.shape[0]//2),
                                                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), (0, 0, 200), 2)
        else:
            # Display welcome message if no exercise is running
            cv2.putText(frame, "Select an exercise to begin", (frame.shape[1]//2 - 180, frame.shape[0]//2),
                       cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
            
            # Show available exercises
            exercises = get_available_exercises()
            cv2.putText(frame, f"Available: {len(exercises)} exercises", (frame.shape[1]//2 - 120, frame.shape[0]//2 + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (frame.shape[1] - 100, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                
        # Encode the frame in JPEG format
        with lock:
            output_frame = frame.copy()
            
        # Yield the frame in byte format
        ret, buffer = cv2.imencode('.jpg', output_frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def generate_face_frames():
    """Face panel stream: track face, zoom crop, facial fatigue HUD."""
    global latest_raw_frame, latest_pose_landmarks, _facial_status

    tracker = get_face_tracker()
    placeholder = _encode_placeholder_frame(
        "Waiting for camera...\nStart body camera first",
        size=(480, 480),
    )
    last_init_attempt = 0.0

    while True:
        frame = None
        pose_lm = None
        with frame_lock:
            if latest_raw_frame is not None:
                frame = latest_raw_frame.copy()
            if latest_pose_landmarks is not None:
                pose_lm = latest_pose_landmarks

        if frame is None:
            now = time.time()
            if now - last_init_attempt > 2.0:
                read_camera_frame()
                last_init_attempt = now
            if placeholder:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + placeholder + b'\r\n')
            time.sleep(0.1)
            continue

        try:
            face_view, status = tracker.process_frame(frame, pose_landmarks=pose_lm)
        except Exception as e:
            logger.error(f"Face processing error: {e}")
            traceback.print_exc()
            time.sleep(0.05)
            continue
        _facial_status = status

        ret, buffer = cv2.imencode('.jpg', face_view)
        if not ret:
            continue
        chunk = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + chunk + b'\r\n')


@app.route('/')
def index():
    """Home page with exercise selection"""
    logger.info("Rendering index page")
    try:
        return render_template('index.html')
    except Exception as e:
        logger.error(f"Error rendering index: {e}")
        return f"Error rendering template: {str(e)}", 500

@app.route('/emg')
def emg():
    """MyoWare EMG monitor. Shown as a tab on the home page; also works on its own."""
    return app.send_static_file('emg/emg.html')


@app.route('/rep_events', methods=['GET'])
def get_rep_events():
    """Times of the reps counted by the camera, for marking them in the EMG recording."""
    return jsonify(rep_events)


@app.route('/save_emg', methods=['POST'])
def save_emg():
    """Save the workout's EMG recording next to its rep CSV, as <same name>_emg.csv."""
    if request.mimetype != 'text/csv':
        return jsonify({'success': False, 'error': 'Expected text/csv'}), 415
    if workout_csv_path is None:
        return jsonify({'success': False, 'error': 'CSV recording is off'}), 409
    path = os.path.splitext(workout_csv_path)[0] + '_emg.csv'
    try:
        with open(path, 'xb') as f:  # never overwrite an existing recording
            f.write(request.get_data())
    except OSError as e:
        logger.error(f"Could not save EMG CSV '{path}': {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
    logger.info(f"Saved EMG recording to {path}")
    return jsonify({'success': True, 'file': path})


# ==================== Voice conditions (human clone / AI) ====================

@app.route('/voice')
def voice_page():
    """Record a familiar person's voice, pick the AI voice, generate both voices' clips."""
    return render_template('voice.html')


def _voice_error(e, code=400):
    return jsonify({'success': False, 'error': str(e)}), code


@app.route('/api/voice/state', methods=['GET'])
def voice_state():
    settings = voice_profiles.get_settings()
    return jsonify({
        'success': True,
        'settings': settings,
        'active_voice': voice_profiles.resolve_voice(),
        'profiles': voice_profiles.list_profiles(),
        'ai': {'speaker': settings['ai_speaker'], 'speakers': voice_profiles.AI_SPEAKERS,
               'clips': voice_profiles.clip_status(voice_profiles.AI_ID),
               'job': voice_profiles.job_status(voice_profiles.AI_ID)},
        'script': voice_profiles.load_script(),
        'xtts_installed': voice_profiles.xtts_installed(),
        'min_sample_sec': voice_profiles.MIN_SAMPLE_SEC,
    })


@app.route('/api/voice/profiles', methods=['POST'])
def voice_create_profile():
    audio = request.files.get('audio')
    if audio is None:
        return _voice_error('No recording received')
    try:
        meta = voice_profiles.create_profile(
            request.form.get('name', ''), request.form.get('relationship', ''),
            audio.read(), request.form.get('consent') == 'true')
    except ValueError as e:
        return _voice_error(e)
    logger.info(f"Created voice profile {meta['id']} ({meta['sample_sec']}s)")
    return jsonify({'success': True, 'profile': meta})


@app.route('/api/voice/profiles/<pid>', methods=['DELETE'])
def voice_delete_profile(pid):
    try:
        voice_profiles.delete_profile(pid)
    except ValueError as e:
        return _voice_error(e, 404)
    logger.info(f"Deleted voice profile {pid} and its recording")
    return jsonify({'success': True})


@app.route('/api/voice/settings', methods=['POST'])
def voice_settings():
    data = request.json or {}
    changes = {k: data[k] for k in ('condition', 'active_profile', 'ai_speaker') if k in data}
    try:
        settings = voice_profiles.update_settings(**changes)
    except ValueError as e:
        return _voice_error(e)
    return jsonify({'success': True, 'settings': settings, 'active_voice': voice_profiles.resolve_voice()})


@app.route('/api/voice/generate/<target>', methods=['POST'])
def voice_generate(target):
    if not voice_profiles.valid_target(target):
        return _voice_error('Invalid voice id', 404)
    try:
        job = voice_profiles.start_job(target)
    except ValueError as e:
        return _voice_error(e, 404)
    except RuntimeError as e:
        return _voice_error(e, 409)
    return jsonify({'success': True, 'job': job})


@app.route('/api/voice/sample/<pid>', methods=['GET'])
def voice_sample(pid):
    from flask import send_file
    if not voice_profiles.get_profile(pid):
        return _voice_error('No such voice profile', 404)
    return send_file(voice_profiles.sample_path(pid), mimetype='audio/wav', max_age=0)


@app.route('/api/voice/clip/<target>/<phrase_id>', methods=['GET'])
def voice_clip(target, phrase_id):
    from flask import send_file
    if not voice_profiles.valid_target(target):
        return _voice_error('Invalid voice id', 404)
    clip = voice_profiles.clip_path(target, phrase_id)
    if not clip:
        return _voice_error('Clip not generated', 404)
    return send_file(clip, mimetype='audio/wav', max_age=3600)


@app.route('/dashboard')
def dashboard():
    """Dashboard page with workout statistics"""
    logger.info("Rendering dashboard page")
    try:
        # Get data for the dashboard
        recent_workouts = workout_logger.get_recent_workouts(5)
        weekly_stats = workout_logger.get_weekly_stats()
        exercise_distribution = workout_logger.get_exercise_distribution()
        user_stats = workout_logger.get_user_stats()
        
        # Format workouts for display
        formatted_workouts = []
        for workout in recent_workouts:
            formatted_workouts.append({
                'date': workout['date'],
                'exercise': workout['exercise_type'].replace('_', ' ').title(),
                'sets': workout['sets'],
                'reps': workout['reps'],
                'duration': f"{workout['duration_seconds'] // 60}:{workout['duration_seconds'] % 60:02d}"
            })
        
        # Calculate total workouts this week
        weekly_workout_count = sum(day['workout_count'] for day in weekly_stats.values())
        
        return render_template('dashboard.html',
                              recent_workouts=formatted_workouts,
                              weekly_workouts=weekly_workout_count,
                              total_workouts=user_stats['total_workouts'],
                              total_exercises=user_stats['total_exercises'],
                              streak_days=user_stats['streak_days'])
    except Exception as e:
        logger.error(f"Error in dashboard: {e}")
        traceback.print_exc()
        return f"Error loading dashboard: {str(e)}", 500

@app.route('/start_camera', methods=['POST'])
def start_camera_route():
    """Pre-open camera before MJPEG streams connect (avoids double-init race)."""
    ok = initialize_camera()
    return jsonify({
        'success': ok,
        'error': None if ok else 'Could not open webcam. Close Zoom/Teams/Camera app and try again.',
    })


@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/face_feed')
def face_feed():
    """Face-tracking zoom stream with facial fatigue overlay."""
    return Response(generate_face_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop and release camera"""
    global exercise_running, latest_raw_frame, latest_pose_landmarks, _facial_status
    exercise_running = False
    _close_rep_csv_logger()
    latest_raw_frame = None
    latest_pose_landmarks = None
    _facial_status = {}
    tracker = get_face_tracker()
    tracker.reset()
    release_camera()
    logger.info("Camera stopped and released")
    return jsonify({'success': True})

@app.route('/start_exercise', methods=['POST'])
def start_exercise():
    """Start a new exercise based on user selection"""
    global exercise_running, exercise_engine, current_exercise_type
    global exercise_goal, sets_completed, sets_goal
    global workout_start_time, rep_csv_logger, rep_events, workout_csv_path, encouragement_csv_path

    data = request.json
    exercise_type = data.get('exercise_type')
    sets_goal = int(data.get('sets', 3))
    exercise_goal = int(data.get('reps', 10))
    record_csv = bool(data.get('record_csv', True))
    csv_dir = (data.get('csv_dir') or '').strip()
    
    # Initialize camera if not already done
    initialize_camera()
    
    # Reset counters
    sets_completed = 0
    workout_start_time = time.time()
    get_face_tracker().reset()
    encouragement_coach.reset()
    
    # NEW: Use Exercise Engine to load exercise from YAML
    available = get_available_exercises()
    if exercise_type not in available:
        return jsonify({'success': False, 'error': f'Invalid exercise type. Available: {available}'})
    
    # Load exercise
    if not exercise_engine.set_exercise(exercise_type):
        return jsonify({'success': False, 'error': f'Failed to load exercise: {exercise_type}'})

    current_exercise_type = exercise_type

    # For bilateral exercises (e.g. preacher curl): optionally restrict
    # tracking/counting to a single arm so the resting arm can't generate
    # phantom counts. active_side: "left" | "right" | "both"/omitted.
    active_side = data.get('active_side')
    if active_side not in ('left', 'right'):
        active_side = None
    exercise_engine.set_active_side(active_side)

    # Open the per-rep CSV logger (directory chosen by the user)
    _close_rep_csv_logger()
    rep_events = []
    workout_csv_path = None
    encouragement_csv_path = None
    csv_file_path = None
    if record_csv:
        target_dir = csv_dir or DEFAULT_CSV_DIR
        ex = exercise_engine.exercise
        if isinstance(ex, BilateralExercise):
            angle_keys = [f"{side}_angle" for side in ex.sides]
        else:
            angle_keys = list(ex.angles.keys())
        try:
            rep_csv_logger = RepCSVLogger(
                target_dir, exercise_type, angle_keys,
                sets_goal=sets_goal, rep_goal=exercise_goal,
            )
            csv_file_path = rep_csv_logger.filepath
            workout_csv_path = csv_file_path
            encouragement_csv_path = os.path.splitext(csv_file_path)[0] + '_encouragement.csv'
            logger.info(f"Recording reps to {csv_file_path}")
        except Exception as e:
            logger.error(f"Could not start rep CSV logger in '{target_dir}': {e}")
            return jsonify({
                'success': False,
                'error': f"Could not write CSV to folder '{target_dir}': {e}",
            })

    # Start the exercise
    exercise_running = True

    logger.info(f"Started exercise: {exercise_type}, goal: {exercise_goal} reps x {sets_goal} sets")

    return jsonify({
        'success': True,
        'exercise': exercise_type,
        'info': get_exercise_info(exercise_type),
        'csv_file': csv_file_path,
        'voice': voice_profiles.resolve_voice(),
    })

@app.route('/toggle_encouragement', methods=['POST'])
def toggle_encouragement():
    """Turn the AI encouragement voice/banner feature on or off."""
    data = request.json or {}
    enabled = bool(data.get('enabled', True))
    encouragement_coach.set_enabled(enabled)
    return jsonify({'success': True, 'enabled': enabled})

@app.route('/encouragement_audio/<int:trigger_id>', methods=['GET'])
def encouragement_audio(trigger_id):
    """
    Spoken audio for an encouragement line, for the Unity coach avatar: the
    active voice condition's pre-generated clip.
    Raw PCM: 16-bit signed little-endian mono at the X-Sample-Rate header.
    404 means "no voice for this one" - Unity then shows the text only.
    """
    import wave
    status = encouragement_coach.get_status()
    voice = voice_profiles.resolve_voice()
    clip = None
    if trigger_id == status['encouragement_trigger_id'] and voice['target']:
        clip = voice_profiles.clip_path(voice['target'], status['encouragement_phrase_id'])
    if not clip:
        return jsonify({'success': False, 'error': 'Audio not available'}), 404
    with wave.open(clip) as w:
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    return Response(pcm, mimetype='application/octet-stream',
                    headers={'X-Sample-Rate': str(rate)})

@app.route('/stop_exercise', methods=['POST'])
def stop_exercise():
    """Stop the current exercise and log the workout"""
    global exercise_running, exercise_engine, current_exercise_type
    global workout_start_time, sets_completed, exercise_goal, sets_goal
    
    if exercise_running and exercise_engine.exercise:
        # Calculate duration
        duration = int(time.time() - workout_start_time) if workout_start_time else 0
        
        # Get final form score
        avg_form_score = exercise_engine.exercise.avg_form_score
        
        # Log the workout
        current_counter = exercise_engine.get_counter()
        workout_logger.log_workout(
            exercise_type=current_exercise_type,
            sets=sets_completed + (1 if current_counter > 0 else 0),
            reps=exercise_goal,
            duration_seconds=duration
        )
        
        logger.info(f"Workout stopped. Avg form score: {avg_form_score}")

    exercise_running = False
    _close_rep_csv_logger()
    return jsonify({'success': True})

@app.route('/get_status', methods=['GET'])
def get_status():
    """Return current exercise status"""
    global exercise_engine, sets_completed, exercise_goal, sets_goal, exercise_running
    
    status = {
        'exercise_running': exercise_running,
        'exercise_name': 'N/A',
        'current_reps': exercise_engine.get_counter() if exercise_engine.exercise else 0,
        'current_set': sets_completed + 1 if exercise_running else 0,
        'total_sets': sets_goal,
        'rep_goal': exercise_goal
    }

    # Add form score if exercise is running
    if exercise_running and exercise_engine.exercise:
        ex_status = exercise_engine.get_status()
        status['exercise_name'] = ex_status.get('display_name', ex_status.get('name', 'N/A'))
        status['form_score'] = ex_status.get('form_score', 100)
        status['avg_form_score'] = ex_status.get('avg_form_score', 100)
        status['form_grade'] = ex_status.get('form_grade', 'A')
        status['fatigue_score'] = ex_status.get('fatigue_score', 100)
        status['fatigue_level'] = ex_status.get('fatigue_level', 'fresh')
        status['fatigue_signals'] = ex_status.get('signals', {})
        status['fatigue_messages'] = ex_status.get('messages', [])
        status['live_shakiness'] = ex_status.get('live_shakiness', 0)

        # Fatigue-aware encouragement: performing well / slowing down /
        # struggling with the final reps (set completion fires from the frame loop)
        encouragement_coach.maybe_trigger(
            current_reps=status['current_reps'],
            rep_goal=exercise_goal,
            current_set=status['current_set'],
            fatigue_score=status['fatigue_score'],
            fatigue_level=status['fatigue_level'],
            fatigue_signals=status['fatigue_signals'],
            rep_durations=ex_status.get('rep_durations', []),
            current_rep_elapsed=ex_status.get('current_rep_elapsed', 0.0),
        )

        # Flatten the movement signals Unity polls for (only populated once
        # enough reps have been recorded to compare against a baseline).
        # NOTE: named to avoid colliding with the "rom"/"shakiness" keys
        # already nested inside fatigue_signals - Unity's JSON reader does a
        # flat substring search and would otherwise grab the wrong value.
        signals = ex_status.get('signals') or {}
        velocity = signals.get('velocity') if isinstance(signals, dict) else None
        rom = signals.get('rom') if isinstance(signals, dict) else None
        status['rep_velocity'] = velocity.get('current_deg_per_sec', 0) if velocity else 0
        status['rom_deg'] = rom.get('current_deg', 0) if rom else 0

    # Outside the running check: the last set's "set complete" line arrives
    # in the same poll that reports the workout has ended
    status.update(encouragement_coach.get_status())
    status['encouragement_audio_url'] = _encouragement_audio_url(status['encouragement_phrase_id'])
    status['voice_condition'] = voice_profiles.get_settings()['condition']

    if _facial_status:
        status['facial_fatigue_score'] = _facial_status.get('facial_fatigue_score', 100)
        status['facial_fatigue_level'] = _facial_status.get('facial_fatigue_level', 'fresh')
        status['facial_signals'] = _facial_status.get('facial_signals', {})
        status['facial_messages'] = _facial_status.get('facial_messages', [])
        status['face_detected'] = _facial_status.get('face_detected', False)
        status['face_tracking'] = _facial_status.get('tracking', False)

        # Flatten the facial signals Unity polls for.
        facial_signals = _facial_status.get('facial_signals') or {}
        ear = facial_signals.get('ear') if isinstance(facial_signals, dict) else None
        status['eyes_ear'] = ear.get('current', 0) if ear else 0
        status['blink_rate'] = facial_signals.get('blink_rate_per_min', 0) if isinstance(facial_signals, dict) else 0

    return jsonify(status)

@app.route('/exercises', methods=['GET'])
def list_exercises():
    """Return list of all available exercises"""
    exercises = get_available_exercises()
    exercises_info = {ex: get_exercise_info(ex) for ex in exercises}
    return jsonify({
        'exercises': exercises,
        'info': exercises_info,
        'count': len(exercises)
    })

@app.route('/profile')
def profile():
    """User profile page"""
    # Default user data (would come from database in production)
    user = {
        'name': '',
        'initials': 'FT',
        'title': 'Amateur Athlete',
        'joined': 'January 2026',
        'age': None,
        'gender': None,
        'height': None,
        'weight': None
    }
    
    # Calculate stats from workout logger
    stats = {
        'total_workouts': 0,
        'total_reps': 0,
        'total_minutes': 0,
        'streak': 0,
        'weekly_workouts': 0,
        'today_reps': 0,
        'avg_form_score': 85
    }
    
    # Try to get stats from workout logger
    try:
        workout_stats = workout_logger.get_dashboard_stats()
        stats['total_workouts'] = workout_stats.get('total_workouts', 0)
        stats['streak'] = workout_stats.get('streak_days', 0)
        stats['weekly_workouts'] = workout_stats.get('weekly_workouts', 0)
        
        # Get total reps from recent workouts
        recent = workout_logger.get_recent_workouts(100)
        stats['total_reps'] = sum(w.get('reps', 0) for w in recent)
        stats['total_minutes'] = sum(w.get('duration', 0) for w in recent)
    except Exception as e:
        logger.warning(f"Could not load workout stats: {e}")
    
    # Get favorite exercises
    favorites = []
    try:
        exercise_stats = workout_logger.get_exercise_stats()
        favorites = [
            {'name': ex['exercise'].replace('_', ' ').title(), 'count': ex['count']}
            for ex in exercise_stats[:5]
        ]
    except Exception as e:
        logger.warning(f"Could not load favorites: {e}")
    
    # Settings defaults
    settings = {
        'notifications': True,
        'dark_mode': False,
        'sounds': True,
        'units': 'metric'
    }
    
    # Calculate progress percentages for goals
    stats['weekly_progress'] = min(100, int((stats['weekly_workouts'] / 5) * 100))
    stats['reps_progress'] = min(100, int((stats['today_reps'] / 50) * 100))
    stats['form_progress'] = min(100, stats['avg_form_score'])
    
    return render_template('profile.html', 
                          user=user, 
                          stats=stats, 
                          favorites=favorites,
                          settings=settings)

@app.route('/api/profile/update', methods=['POST'])
def update_profile():
    """Update user profile - API endpoint"""
    try:
        data = request.get_json()
        # In a real app, this would save to a database
        # For now, we just acknowledge the update
        return jsonify({'success': True, 'message': 'Profile updated'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================
# VIDEO ANALYSIS ROUTES
# ============================================

@app.route('/video_analysis')
def video_analysis():
    """Video analysis page"""
    return render_template('video_analysis.html')

@app.route('/api/video/upload', methods=['POST'])
def upload_video():
    """Upload video for analysis"""
    if 'video' not in request.files:
        return jsonify({'success': False, 'error': 'No video file provided'})
    
    video_file = request.files['video']
    exercise_type = request.form.get('exercise_type')
    
    if not exercise_type:
        return jsonify({'success': False, 'error': 'No exercise type specified'})
    
    if video_file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    # Check file size (in memory before saving)
    video_file.seek(0, 2)  # Seek to end
    file_size = video_file.tell()
    video_file.seek(0)  # Seek back to start
    
    max_size_bytes = MAX_VIDEO_SIZE_MB * 1024 * 1024
    if file_size > max_size_bytes:
        return jsonify({
            'success': False, 
            'error': f'Video çok büyük! Max {MAX_VIDEO_SIZE_MB}MB, yüklenen: {file_size / (1024*1024):.1f}MB'
        })
    
    # Generate unique ID
    video_id = str(uuid.uuid4())
    
    # Save video
    filename = f"{video_id}_{video_file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    video_file.save(filepath)
    
    # Check video duration
    cap = cv2.VideoCapture(filepath)
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps
        cap.release()
        
        if duration > MAX_VIDEO_DURATION_SEC:
            os.remove(filepath)  # Delete the uploaded file
            return jsonify({
                'success': False,
                'error': f'Video çok uzun! Max {MAX_VIDEO_DURATION_SEC} saniye, yüklenen: {duration:.0f} saniye'
            })
    
    # Initialize analysis state
    video_analyses[video_id] = {
        'status': 'processing',
        'progress': 0,
        'filepath': filepath,
        'exercise_type': exercise_type,
        'reps': 0,
        'form_score': 100,
        'avg_form_score': 100,
        'grade': 'A',
        'state': 'READY',
        'feedback': '',
        'engine': ExerciseEngine(),
        'total_frames': 0,
        'processed_frames': 0
    }
    
    # Load exercise into engine (not used in subprocess mode, but keep for status)
    video_analyses[video_id]['engine'].set_exercise(exercise_type)
    
    # Start background processing using subprocess
    thread = threading.Thread(target=process_video_subprocess, args=(video_id,))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'video_id': video_id,
        'message': 'Video uploaded, processing started'
    })

def process_video_subprocess(video_id):
    """Process video in a separate subprocess to avoid memory issues"""
    import subprocess
    import json
    
    logger.info(f"Starting video processing (subprocess) for {video_id}")
    
    analysis = video_analyses.get(video_id)
    if not analysis:
        logger.error(f"Analysis not found for {video_id}")
        return
    
    analysis['status'] = 'processing'
    
    # Output paths
    output_json_path = os.path.join(UPLOAD_FOLDER, f"{video_id}_results.json")
    output_video_path = os.path.join(UPLOAD_FOLDER, f"{video_id}_processed.mp4")
    
    try:
        # Run video processor in subprocess WITH output video
        cmd = [
            sys.executable,  # Use same Python interpreter
            'video_processor.py',
            analysis['filepath'],
            analysis['exercise_type'],
            output_json_path,
            output_video_path  # NEW: Output video with skeleton overlay
        ]
        
        logger.info(f"Running subprocess: {' '.join(cmd)}")
        
        # Start subprocess - capture output for debugging
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Combine stderr with stdout
            cwd=os.path.dirname(os.path.abspath(__file__)),
            text=True,
            bufsize=1
        )
        
        # Monitor progress by reading output JSON periodically
        while process.poll() is None:
            # Read any available output
            try:
                line = process.stdout.readline()
                if line:
                    logger.info(f"[Subprocess] {line.strip()}")
            except:
                pass
            
            time.sleep(0.3)
            try:
                if os.path.exists(output_json_path):
                    with open(output_json_path, 'r') as f:
                        results = json.load(f)
                    analysis['progress'] = results.get('progress', 0)
                    analysis['reps'] = results.get('reps', 0)
                    analysis['form_score'] = results.get('form_score', 100)
                    analysis['avg_form_score'] = results.get('avg_form_score', 100)
                    analysis['grade'] = results.get('grade', 'A')
                    analysis['state'] = results.get('state', 'UNKNOWN')
                    analysis['feedback'] = results.get('feedback', '')
            except:
                pass
        
        # Process finished - read final results
        stdout, stderr = process.communicate()
        
        if process.returncode == 0 and os.path.exists(output_json_path):
            with open(output_json_path, 'r') as f:
                results = json.load(f)
            
            analysis['status'] = results.get('status', 'completed')
            analysis['progress'] = 100
            analysis['reps'] = results.get('reps', 0)
            analysis['form_score'] = results.get('form_score', 100)
            analysis['avg_form_score'] = results.get('avg_form_score', 100)
            analysis['grade'] = results.get('grade', 'A')
            analysis['state'] = results.get('state', 'COMPLETED')
            analysis['feedback'] = results.get('feedback', '')
            
            # Get actual output video path from results (extension may have changed)
            actual_output_video = results.get('output_video', output_video_path)
            if actual_output_video and os.path.exists(actual_output_video):
                analysis['processed_video'] = actual_output_video
            elif os.path.exists(output_video_path):
                analysis['processed_video'] = output_video_path
            else:
                # Try .avi extension as fallback
                avi_path = output_video_path.rsplit('.', 1)[0] + '.avi'
                if os.path.exists(avi_path):
                    analysis['processed_video'] = avi_path
                else:
                    analysis['processed_video'] = None
            
            if results.get('error'):
                analysis['status'] = 'error'
                analysis['error'] = results['error']
            
            logger.info(f"Video processing completed: {analysis['reps']} reps, output: {output_video_path}")
        else:
            analysis['status'] = 'error'
            analysis['error'] = f"Subprocess failed: {stderr.decode()}"
            logger.error(f"Subprocess error: {stderr.decode()}")
        
        # Cleanup JSON file (keep processed video for download)
        try:
            if os.path.exists(output_json_path):
                os.remove(output_json_path)
            # Delete original video (keep processed one)
            if os.path.exists(analysis['filepath']):
                os.remove(analysis['filepath'])
        except Exception as e:
            logger.warning(f"Cleanup error: {e}")
            
    except Exception as e:
        logger.error(f"Subprocess error: {e}")
        analysis['status'] = 'error'
        analysis['error'] = str(e)

@app.route('/api/video/processed/<video_id>', methods=['GET'])
def get_processed_video(video_id):
    """Serve the processed video with skeleton overlay"""
    from flask import send_file
    
    analysis = video_analyses.get(video_id)
    
    if not analysis:
        return jsonify({'error': 'Video ID not found'}), 404
    
    processed_video = analysis.get('processed_video')
    if not processed_video or not os.path.exists(processed_video):
        return jsonify({'error': 'Processed video not ready'}), 404
    
    # Determine MIME type based on extension
    if processed_video.endswith('.avi'):
        mimetype = 'video/x-msvideo'
    elif processed_video.endswith('.webm'):
        mimetype = 'video/webm'
    else:
        mimetype = 'video/mp4'
    
    return send_file(processed_video, mimetype=mimetype, as_attachment=False)

@app.route('/api/video/status/<video_id>', methods=['GET'])
def get_video_status(video_id):
    """Get video analysis status"""
    analysis = video_analyses.get(video_id)
    
    if not analysis:
        return jsonify({'status': 'not_found', 'error': 'Video ID not found'})
    
    # Check if processed video is ready
    has_processed_video = False
    if analysis.get('processed_video') and os.path.exists(analysis.get('processed_video', '')):
        has_processed_video = True
    
    return jsonify({
        'status': analysis['status'],
        'progress': analysis['progress'],
        'reps': analysis['reps'],
        'form_score': analysis['form_score'],
        'avg_form_score': analysis['avg_form_score'],
        'grade': analysis['grade'],
        'state': analysis['state'],
        'feedback': analysis['feedback'],
        'has_processed_video': has_processed_video,
        'processed_video_url': f'/api/video/processed/{video_id}' if has_processed_video else None
    })

@app.route('/api/video/analyze_frame', methods=['POST'])
def analyze_video_frame():
    """Analyze a single frame from video (real-time overlay)"""
    if 'frame' not in request.files:
        return jsonify({'success': False, 'error': 'No frame provided'})
    
    video_id = request.form.get('video_id')
    analysis = video_analyses.get(video_id)
    
    if not analysis:
        return jsonify({'success': False, 'error': 'Video ID not found'})
    
    # DISABLED: This endpoint creates new PoseEstimator which causes memory issues
    # Video analysis is handled by subprocess instead
    return jsonify({
        'success': False, 
        'error': 'Real-time frame analysis disabled. Use subprocess-based video analysis instead.',
        'reps': analysis.get('reps', 0) if analysis else 0,
        'form_score': analysis.get('form_score', 100) if analysis else 100,
        'grade': analysis.get('grade', 'A') if analysis else 'A',
        'state': analysis.get('state', 'PROCESSING') if analysis else 'PROCESSING',
        'feedback': analysis.get('feedback', '') if analysis else ''
    })

if __name__ == '__main__':
    try:
        # List available exercises on startup
        exercises = get_available_exercises()
        logger.info(f"Available exercises: {exercises}")
        
        logger.info("Starting the Flask application on http://127.0.0.1:5000")
        print("=" * 50)
        print("🏋️ FITNESS TRAINER WITH POSE ESTIMATION")
        print("=" * 50)
        print(f"📋 Available exercises: {len(exercises)}")
        for ex in exercises:
            print(f"   • {ex}")
        print("-" * 50)
        print("🌐 Open http://127.0.0.1:5000 in your browser")
        print("=" * 50)
        # threaded=True: /video_feed blocks; without threads Start Workout cannot reach the server
        app.run(debug=False, threaded=True, use_reloader=False)
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        traceback.print_exc()
