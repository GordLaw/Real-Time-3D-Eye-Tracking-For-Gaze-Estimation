# Instance 4:
    GPT
    Prompt: can i get the starter code for mediapipe
    
    Response: (I don't have the full original response but this was the code output of it)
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

# Instance 2:
    GPT
    Prompt: 
        can you help me adapt the following model to account for a z value

        def get_features(gaze):
            x, y = gaze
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
                    float(features @ coefficients_y),
                ], dtype=np.float64
            )

    Response: 
        Absolutely\! You can extend your existing quadratic polynomial regression model to accept three inputs (`x`, `y`, and `z`) instead of two.

        The key is to expand the feature vector to include:

        - The three individual variables: $x, y, z$
        - All pairwise interaction terms: $xy, xz, yz$
        - The squared terms: $x^2, y^2, z^2$
        - A constant bias term: $1$

        This gives you 10 features instead of 6.

        ## Updated code

        python

        ```python

        def get_features(gaze):
            x, y, z = gaze
            return np.array([
                1.0,
                x, y, z,
                x * y, x * z, y * z,
                x * x, y * y, z * z
            ], dtype=np.float64)


        def fit(gaze_samples, screen_targets):
            features = np.vstack([get_features(sample) for sample in gaze_samples])
            targets = np.asarray(screen_targets, dtype=np.float64)

            if np.linalg.matrix_rank(features) < 10:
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
                float(features @ coefficients_y),
            ], dtype=np.float64)
        ```

        ## What the model looks like mathematically

        Your original model was:

        $$
        f(x,y)=a_0+a_1x+a_2y+a_3xy+a_4x^2+a_5y^2
        $$

        The updated model is:

        $$
        \begin{aligned}
        f(x,y,z) = {} & a_0+a_1x+a_2y+a_3z\\
        &+a_4xy+a_5xz+a_6yz\\
        &+a_7x^2+a_8y^2+a_9z^2
        \end{aligned}
        $$

        You have this model independently predicting both screen coordinates:

        - `coefficients_x`: predicts screen X.
        - `coefficients_y`: predicts screen Y.

        One important consideration: You now need at least 10 linearly independent calibration samples for the model to be fully determined. In practice, I'd recommend collecting more than 10 samples (ideally 20–30 or more) distributed across the screen and across the range of your three input variables.

        The rest of your implementation can stay exactly the same\!

---
    Prompt: What is if i want to stay with 9 point calibration

    Response: 
        Yes, but with one important limitation.

        Your updated model has 10 coefficients per output, so you need at least 10 linearly independent calibration samples to uniquely determine all coefficients.

        With 9 calibration points:

        - The feature matrix will have at most rank 9.
        - `np.linalg.matrix_rank(features) < 10` will always be `True`.
        - You cannot uniquely determine all 10 coefficients using least squares.

        ### Your options

        1. Use 10 features instead of 9: Add at least one more calibration point. This is the best option if you want to preserve the full quadratic model.
        2. Reduce the model to 9 features: Remove one term, for example `x * y`:

        python

        ```python
        return np.array([
            1.0,
            x, y, z,
            x * z, y * z,
            x * x, y * y, z * z
        ], dtype=np.float64)
        ```

        Then change the rank check to:

        python

        ```python
        if np.linalg.matrix_rank(features) < 9:
            return False
        ```

        3\. Use regularization: You can use Ridge regression to estimate coefficients with only 9 points, although the solution won't be uniquely determined by the data alone.

        My recommendation: If you're building a gaze calibration system, I'd try to keep the full 10-feature model and collect at least 10 points. If you're restricted to exactly 9 calibration points, use a reduced model and validate its accuracy.

# Instance 3:
    Gemini
    Prompt:  
        im having a hard time explain this portion of code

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

    Response: 
        At a high level, `compute_head_frame` uses **Principal Component Analysis (PCA)** on your nose landmarks to build a **3D local coordinate system** (a center point and 3 orientation axes) that moves and rotates with your head.

        It uses the nose specifically because it is a rigid part of the face that doesn't deform much when you blink or talk.

        ### Step-by-step breakdown

        1. **Find the center of the nose (`points_3d`, `head_center`, `centered`)**
        * Converts the selected nose landmarks into 3D coordinates.
        * Averages them to find `head_center` (the origin of the head's coordinate frame), then shifts all points so they are centered around `(0, 0, 0)`.


        2. **Find the head's 3D orientation (`cov`, `eigvals`, `eigvecs`)**
        * Computes the covariance matrix of the centered nose points and extracts its **eigenvectors** and **eigenvalues**.
        * Geometrically, the eigenvectors are three perpendicular axes aligned with the shape of the nose (the direction of greatest spread, second-greatest spread, and least spread).
        * `eigvecs[:, np.argsort(-eigvals)]` sorts those axes from largest to smallest spread so the axis order stays consistent.


        3. **Ensure a valid 3D rotation (`np.linalg.det(eigvecs) < 0`)**
        * Eigenvectors can form a "mirrored" (left-handed) coordinate system, which has a determinant of `-1`.
        * Flipping the third axis (`eigvecs[:, 2] *= -1`) forces the determinant to `+1`, guaranteeing a valid right-handed rotation matrix.


        4. **Euler angle conversion (`r.as_euler` → `R_final`)**
        * Converts the rotation matrix into `roll`, `pitch`, and `yaw` angles, multiplies `yaw` and `roll` by `1`, and converts back to a matrix.
        * **Note:** Because multiplying by `1` does nothing, this block is currently a no-op—it's just scaffolding left in place in case you ever need to invert an axis (e.g., `yaw *= -1`).


        5. **Stop the axes from randomly flipping (`ref_matrix_container`)**
        * Eigenvectors have **sign ambiguity**: both $+\mathbf{v}$ and $-\mathbf{v}$ are mathematically valid, so PCA can randomly flip an axis 180° from one frame to the next.
        * On the first frame, the code saves `R_final` as a reference (`R_ref`).
        * On every subsequent frame, it checks the dot product between each new axis and its reference axis. If the dot product is negative (pointing in the opposite direction), it flips that axis back with `*= -1`.



        ### What it returns

        * **`head_center`**: The 3D anchor point of the head.
        * **`R_final`**: The 3×3 rotation matrix describing how the head is tilted/turned.
        * **`points_3d`**: The raw 3D nose points, passed to `compute_scale` later to estimate how close or far the head is from the camera.

---

        Prompt: Explain how R_final and head_center from compute_head_frame are used in get_gaze_sample to calculate the gaze vector.

        Response: MediaPipe tracks the **pupil** (on the front surface of the eye), but to know which direction you're looking, you need a vector pointing from the **center of the eyeball** out through the pupil.

        Because MediaPipe doesn't detect the inside of your eyeball, your code estimates where each eyeball center is once (during calibration) and uses `head_center` and `R_final` to "glue" those eyeball centers to your head so they move and rotate with you.

        ---

        ### Phase 1: Saving the eyeball center in head-local space (when you press `c`)

        Before `get_gaze_sample` ever runs, pressing `c` locks in the eyeball center relative to your nose:

        ```python
        left_sphere_local_offset = R_final.T @ (pupil_3d_left - head_center)
        left_sphere_local_offset += BASE_EYE_RADIUS * camera_dir_local

        ```

        1. **`pupil_3d_left - head_center`** finds the vector from your nose center to your pupil in camera space.
        2. **`R_final.T @ (...)`** multiplies by the transpose (inverse) of `R_final`, converting that vector into your **head's local coordinate system**. Now the offset is stored relative to your head, not the camera.
        3. **`+ BASE_EYE_RADIUS * camera_dir_local`** pushes that point straight back into your head by 20 units (the assumed eye radius), placing it at the estimated center of the eyeball.

        ---

        ### Phase 2: Rebuilding the eyeball center and gaze (`get_gaze_sample`)

        On every live frame, `get_gaze_sample` reverses that transformation to find where the eyeball centers are *right now*:

        ```python
        left_scale = nose_scale / left_calibration_nose_scale
        left_eye_center = head_center + R_final @ (left_sphere_local_offset * left_scale)

        ```

        1. **Scale for distance (`left_sphere_local_offset * left_scale`)**: If you lean closer to or further from the webcam, `nose_scale` grows or shrinks, scaling the eyeball offset proportionally.
        2. **Rotate into camera space (`R_final @ (...)`)**: Multiplies the local offset by the current `R_final` so the eyeball position tilts and turns with your head.
        3. **Translate to current head position (`head_center + ...`)**: Anchors the rotated offset to your nose's current 3D position, giving you `left_eye_center` in camera space.

        Finally, it computes the gaze vector:

        ```python
        left_direction = normalize(pupil_3d_left - left_eye_center)
        right_direction = normalize(pupil_3d_right - right_eye_center)
        return normalize(left_direction + right_direction)

        ```

        * Subtracting `left_eye_center` from `pupil_3d_left` gives the 3D ray shooting from the center of the eyeball out through the pupil.
        * Normalizing both eye vectors and averaging them (`normalize(left_direction + right_direction)`) produces a single, smoother 3D gaze direction.

# Instance 4:
    Gemini
    Prompt: what is PCA-based orientation

    Response: 
        **PCA-based orientation** is a technique used in computer vision, robotics, and 3D geometry to estimate the natural alignment (heading, tilt, or 3D rotation) of an object by applying Principal Component Analysis (PCA) to its point coordinates.

        Instead of relying on a template or machine learning model, it finds the orthogonal axes along which the object's points spread out the most—typically aligning with the object's length, width, and thickness.

        ---

        ### How It Works

        Given a set of $N$ points $\mathbf{p}_1, \dots, \mathbf{p}_N$ (from a 2D binary mask, contour, or 3D point cloud):

        1. **Find the centroid:** Compute the mean position of all points:

        $$\bar{\mathbf{p}} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{p}_i$$


        2. **Center the points:** Shift the object to the origin:

        $$\mathbf{x}_i = \mathbf{p}_i - \bar{\mathbf{p}}$$


        3. **Compute the covariance matrix:** Measure how the coordinates vary together:

        $$\mathbf{C} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{x}_i \mathbf{x}_i^T$$


        4. **Compute eigenvectors and eigenvalues:** Solve $\mathbf{C}\mathbf{v}_k = \lambda_k \mathbf{v}_k$ and sort the eigenvalues from largest to smallest ($\lambda_1 \ge \lambda_2 \ge \lambda_3$).
        5. **Extract the orientation:**
        * **In 2D:** The first eigenvector $\mathbf{v}_1 = (v_{1x}, v_{1y})$ points along the object's major axis, giving the orientation angle $\theta = \operatorname{atan2}(v_{1y}, v_{1x})$.
        * **In 3D:** The unit eigenvectors form a rotation matrix $\mathbf{R} = [\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3]$, where $\mathbf{v}_1$ is the primary axis (length), $\mathbf{v}_2$ is the secondary axis (width), and $\mathbf{v}_3$ is the tertiary axis (thickness).



        ---

        ### Common Applications

        * **Oriented Bounding Boxes (OBB):** Rotating a bounding box to match an object's principal axes for a much tighter fit than an axis-aligned box.
        * **Robotic Grasping:** Aligning a parallel-jaw gripper perpendicular to the major axis ($\mathbf{v}_1$) of an unknown object.
        * **3D Point Cloud Registration:** Providing a fast, coarse initial alignment between two scans before refining with ICP.
        * **2D Image Analysis:** Measuring the angle of segmented blobs, biological cells, or skewed text.

        ---

        ### Key Limitations

        * **180° Sign Ambiguity:** If $\mathbf{v}_1$ is a valid eigenvector, $-\mathbf{v}_1$ is equally valid. PCA knows the *line* an object lies along, not which end is the "front" versus the "back."
        * **Symmetry Degeneracy:** For symmetric shapes like circles, squares, or spheres, the eigenvalues are nearly equal ($\lambda_1 \approx \lambda_2$). This makes the principal axes arbitrary and unstable under small amounts of noise.
        * **Outliers and Partial Views:** Because covariance squares distances, stray noise points—or viewing only one side of a 3D object with a depth camera—can noticeably skew the resulting axes.
        * **Handedness in 3D:** Raw eigenvectors can occasionally form a left-handed frame ($\det(\mathbf{R}) = -1$). To guarantee a valid right-handed rotation matrix, recompute the third axis as $\mathbf{v}_3 = \mathbf{v}_1 \times \mathbf{v}_2$.