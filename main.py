import cv2
import time
import mediapipe as mp
import numpy as np
from scipy.spatial.transform import Rotation as Rscipy
import ctypes
from collections import deque

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

LEFT_PUPIL = 468
RIGHT_PUPIL = 473
NOSE_INDICES = [
    4, 45, 275, 220, 440, 1, 5, 51,
    281, 44, 274, 241, 461, 125, 354,
    218, 438, 195, 167, 393, 165, 391,
    3, 248
]

BASE_EYE_RADIUS = 20.0
FILTER_LENGTH = 10
combined_gaze_directions = deque(maxlen=FILTER_LENGTH)

CALIBRATION_FRAMES = 40
CALIBRATION_POINTS = [
    (x, y)
    for y in (0.10, 0.30, 0.50, 0.70, 0.90)
    for x in (0.10, 0.30, 0.50, 0.70, 0.90)
]


latest_landmarks = None
R_ref_nose = [None]

left_sphere_locked = False
left_sphere_local_offset = None
left_calibration_nose_scale = None

right_sphere_locked = False
right_sphere_local_offset = None
right_calibration_nose_scale = None


# Global variable to store the latest bounding box coordinates from the async thread
latest_bounding_box = None

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_bounding_box
    global latest_landmarks
    
    if result.face_landmarks and len(result.face_landmarks) > 0:
        # Get the 468 landmarks for the first detected face
        latest_landmarks = result.face_landmarks[0]
        
        # Extract all X and Y coordinates (these are normalized between 0.0 and 1.0)
        x_coords = [landmark.x for landmark in latest_landmarks]
        y_coords = [landmark.y for landmark in latest_landmarks]
        
        # Find the edges of the face
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # Store them in the global variable to be drawn by the main thread
        latest_bounding_box = (x_min, y_min, x_max, y_max)
    else:
        # No face detected
        latest_bounding_box = None
        latest_landmarks = None

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_faces=1,
    result_callback=on_result,
)

def get_3d_point(landmark, width, height):
    return np.array([
        landmark.x * width,
        landmark.y * height,
        landmark.z * width
    ], dtype=np.float64)

def normalize(vec):
    v = np.asarray(vec, dtype=float)
    n = np.linalg.norm(vec)
    if n <= 1e-9:
        return None
    return v / n

def compute_head_frame(landmarks, indices, ref_matrix_container, width, height):
    points_3d = np.array([
        get_3d_point(landmarks[i], width, height)
        for i in indices
    ], dtype=np.float64)

    head_center = np.mean(points_3d, axis=0)
    centered = points_3d - head_center

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(-eigvals)]

    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1

    r = Rscipy.from_matrix(eigvecs)
    roll, pitch, yaw = r.as_euler('zyx', degrees=False)
    yaw *= 1
    roll *= 1
    R_final = Rscipy.from_euler('zyx', [roll, pitch, yaw]).as_matrix()

    if ref_matrix_container[0] is None:
        ref_matrix_container[0] = R_final.copy()
    else:
        R_ref = ref_matrix_container[0]
        for i in range(3):
            if np.dot(R_final[:, i], R_ref[:, i]) < 0:
                R_final[:, i] *= -1

    return head_center, R_final, points_3d


def compute_scale(points_3d):
    # Use average pairwise distance for robustness
    n = len(points_3d)
    total = 0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(points_3d[i] - points_3d[j])
            total += dist
            count += 1
    return total / count if count > 0 else 1.0

def get_gaze_sample(pupil_3d_left, pupil_3d_right, nose_scale, head_center, R_final):
    left_scale = nose_scale / left_calibration_nose_scale
    right_scale = nose_scale / right_calibration_nose_scale

    left_eye_center = head_center + R_final @ (left_sphere_local_offset * left_scale)
    right_eye_center = head_center + R_final @ (right_sphere_local_offset * right_scale)

    left_direction = normalize(pupil_3d_left - left_eye_center)
    right_direction = normalize(pupil_3d_right - right_eye_center)

    if left_direction is None or right_direction is None:
        return None

    return normalize(left_direction + right_direction)

def draw_calibration_frame(x, y, width, height):
    calibration_frame = np.zeros((height, width, 3), dtype=np.uint8)
    center_x = int(x * width)
    center_y = int(y * height)

    cv2.circle(calibration_frame, (center_x,center_y), 10, (0, 0, 255), -1)
    cv2.circle(calibration_frame, (center_x,center_y), 2, (255, 255, 255), -1)

    return calibration_frame

def get_primary_screen_size():
    try:
        user32 = ctypes.windll.user32
        return (
            int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        )
    except (AttributeError, OSError):
        return None

def run_calibration(cap, start_time):
    scr_w, scr_h = get_primary_screen_size()
    gaze_samples = []
    screen_targets = []

    cv2.namedWindow("Gaze calibration", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Gaze calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN,)

    for index, (x, y) in enumerate(CALIBRATION_POINTS):
        gaze_point_samples = []
        print("index:", index)

        while len(gaze_point_samples) < CALIBRATION_FRAMES:
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            landmarker.detect_async(mp_image, timestamp_ms)
            h, w = frame.shape[:2]

            if latest_landmarks is not None:
                left_pupil = latest_landmarks[LEFT_PUPIL]
                right_pupil = latest_landmarks[RIGHT_PUPIL]
                pupil_3d_left = get_3d_point(left_pupil, w, h)
                pupil_3d_right = get_3d_point(right_pupil, w, h)
                
                head_center, R_final, nose_points_3d = compute_head_frame(
                    latest_landmarks, NOSE_INDICES, R_ref_nose, w, h
                )
                nose_scale = compute_scale(nose_points_3d)

                gaze_point_sample = get_gaze_sample(
                    pupil_3d_left, pupil_3d_right, nose_scale, head_center, R_final
                )

                if gaze_point_sample is not None:
                    gaze_point_samples.append(gaze_point_sample)

            calibration_frame = draw_calibration_frame(x, y, scr_w, scr_h)
            cv2.imshow("Gaze calibration", calibration_frame)   

            key = cv2.waitKey(25) & 0xFF

            if key == 27:
                cv2.destroyWindow("Gaze calibration")
                return None

        gaze_samples.append(np.median(gaze_point_samples, axis=0))
        screen_targets.append(np.array([x, y], dtype=np.float64))

    cv2.destroyWindow("Gaze calibration")
    print("Calibration complete.")
    return gaze_samples, screen_targets

def get_features(gaze):
    x, y, _ = gaze
    return np.array([1.0, x, y, x * y, x * x, y * y], dtype=np.float64)

def fit(gaze_samples, screen_targets):
    features = np.vstack([get_features(sample) for sample in gaze_samples])
    targets = np.asarray(screen_targets, dtype=np.float64)

    if np.linalg.matrix_rank(features) < 6:
        return False

    coefficients_x = np.linalg.lstsq(features, targets[:, 0], rcond=None)[0]
    coefficients_y = np.linalg.lstsq(features, targets[:, 1], rcond=None)[0]
    return coefficients_x, coefficients_y


def predict_gaze(gaze, coefficients_x, coefficients_y):
    if coefficients_x is None or coefficients_y is None:
        return None

    features = get_features(gaze)
    return np.array([
        float(features @ coefficients_x),
        float(features @ coefficients_y)
    ], dtype=np.float64)


def next_timestamp_ms(start_time):
    global last_timestamp_ms

    elapsed_ms = int((time.monotonic() - start_time) * 1000)
    last_timestamp_ms = max(elapsed_ms, last_timestamp_ms + 1)
    return last_timestamp_ms

calibrated = False
coefficients_x = None
coefficients_y = None
smooth_cursor = None
start_time = time.monotonic()
last_timestamp_ms = -1

with FaceLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue

        # Get frame dimensions to convert normalized coordinates to pixels
        h, w, c = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = next_timestamp_ms(start_time)
        
        # Send the image to the landmarker (runs asynchronously)
        landmarker.detect_async(mp_image, timestamp_ms)

        if latest_bounding_box is not None:
            head_center, R_final, nose_points_3d = compute_head_frame(
                latest_landmarks, NOSE_INDICES, R_ref_nose, w, h
            )
            nose_scale = compute_scale(nose_points_3d)
            gaze = None

            if left_sphere_locked and right_sphere_locked:
                left_pupil = latest_landmarks[LEFT_PUPIL]
                right_pupil = latest_landmarks[RIGHT_PUPIL]
                pupil_3d_left = get_3d_point(left_pupil, w, h)
                pupil_3d_right = get_3d_point(right_pupil, w, h)
                
                head_center, R_final, nose_points_3d = compute_head_frame(
                    latest_landmarks, NOSE_INDICES, R_ref_nose, w, h
                )
                nose_scale = compute_scale(nose_points_3d)

                gaze = get_gaze_sample(
                    pupil_3d_left, pupil_3d_right, nose_scale, head_center, R_final
                )

            if gaze is not None:
                combined_gaze_directions.append(gaze)
                smoothed_gaze = np.mean(combined_gaze_directions, axis=0)

                if calibrated:
                    predicted = predict_gaze(
                        smoothed_gaze, coefficients_x, coefficients_y
                    )

                    if predicted is not None:
                        predicted = np.clip(predicted, 0.0, 1.0)

                        if smooth_cursor is None:
                            smooth_cursor = predicted
                        else:
                            alpha = 0.25
                            smooth_cursor = (
                                alpha * predicted + (1.0 - alpha) * smooth_cursor
                            )

                        screen_size = get_primary_screen_size()

                        if screen_size is not None:
                            screen_width, screen_height = screen_size
                            cursor_x = int( smooth_cursor[0] * screen_width)
                            cursor_y = int(smooth_cursor[1] * screen_height)
                            preview_x = int(smooth_cursor[0] * (w - 1))
                            preview_y = int(smooth_cursor[1] * (h - 1))

                            cv2.circle(
                                frame, (preview_x, preview_y), 12, (0, 255, 255), -1
                            )

                            ctypes.windll.user32.SetCursorPos(cursor_x, cursor_y)

        cv2.imshow('MediaPipe Face Landmarker (Live Stream)', frame)
        key = cv2.waitKey(5) & 0xFF

        if key == 27:
            break
        elif key == ord("c") and not (left_sphere_locked and right_sphere_locked):
            R_ref_nose[0] = None
            head_center, R_final, nose_points_3d = compute_head_frame(
                latest_landmarks, NOSE_INDICES, R_ref_nose, w, h
            )
            current_nose_scale = compute_scale(nose_points_3d)

            left_pupil = latest_landmarks[LEFT_PUPIL]
            right_pupil = latest_landmarks[RIGHT_PUPIL]

            pupil_3d_left = get_3d_point(left_pupil, w, h)
            pupil_3d_right = get_3d_point(right_pupil, w, h)

            camera_dir_world = np.array([0, 0, 1])
            camera_dir_local = R_final.T @ camera_dir_world
        
            left_sphere_local_offset = R_final.T @ (pupil_3d_left - head_center)
            left_sphere_local_offset += BASE_EYE_RADIUS * camera_dir_local
            left_calibration_nose_scale = current_nose_scale
            left_sphere_locked = True

            right_sphere_local_offset = R_final.T @ (pupil_3d_right - head_center)
            right_sphere_local_offset += BASE_EYE_RADIUS * camera_dir_local  # use same camera_dir_local
            right_calibration_nose_scale = current_nose_scale
            right_sphere_locked = True

            result = run_calibration(cap, start_time)
            if result is not None:
                gaze_samples, screen_targets = result
                fitted = fit(gaze_samples, screen_targets)
                if fitted is not False:
                    coefficients_x, coefficients_y = fitted
                    calibrated = True
                    smooth_cursor = None
        
    cap.release()
    cv2.destroyAllWindows()