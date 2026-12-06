import cv2
import time
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Global variable to store the latest bounding box coordinates from the async thread
latest_bounding_box = None

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_bounding_box
    global latest_landmarks
    global latest_transformation_matrix
    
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
        if result.facial_transformation_matrixes:
            latest_transformation_matrix = np.array(
                result.facial_transformation_matrixes[0]
            ).reshape(4, 4)
    else:
        # No face detected
        latest_bounding_box = None
        latest_landmarks = None
        latest_transformation_matrix = None

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_faces=1,
    result_callback=on_result,
    output_facial_transformation_matrixes=True
)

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
        
        timestamp_ms = int(time.time() * 1000)
        
        # Send the image to the landmarker (runs asynchronously)
        landmarker.detect_async(mp_image, timestamp_ms)

        # Draw the rectangle if we have coordinates from the callback
        if latest_bounding_box is not None:
            for index, landmark in enumerate(latest_landmarks):
                # Convert the normalized coordinates (0.0 to 1.0) into actual pixel locations
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                color = (0, 255, 0)

                cv2.circle(frame, (x, y), 1, color, -1)

            x_min_norm, y_min_norm, x_max_norm, y_max_norm = latest_bounding_box
            
            # Convert normalized coordinates (0.0 - 1.0) to actual pixel values
            x1 = int(x_min_norm * w)
            y1 = int(y_min_norm * h)
            x2 = int(x_max_norm * w)
            y2 = int(y_max_norm * h)
            
            # (Optional) Add a slight padding so the box doesn't tightly hug the face edges
            padding = 20
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding * 2) # Extra padding on top for the forehead/hair
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            # Draw the rectangle on the frame (Image, Top-Left, Bottom-Right, Color(BGR), Thickness)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        cv2.imshow('MediaPipe Face Landmarker (Live Stream)', frame)
        
        if cv2.waitKey(5) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()