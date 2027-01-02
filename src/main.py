from collections import deque
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import drawing_utils
POSE_CONNECTIONS = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/pose_landmarker_full.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.6,
    min_pose_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

detector = PoseLandmarker.create_from_options(options)

def smooth_landmarks(current_landmarks, previous_landmarks, alpha=0.2):
    smoothed_landmarks = []

    for i, landmark in enumerate(current_landmarks):
        if previous_landmarks is None:
            x = landmark.x
            y = landmark.y
        else:
            previous = previous_landmarks[i]

            x = alpha * landmark.x + (1 - alpha) * previous[0]
            y = alpha * landmark.y + (1 - alpha) * previous[1]

        smoothed_landmarks.append((x, y))

    return smoothed_landmarks

def draw_graph(frame, history, title, position, graph_width = 350, graph_height = 140, max_value = 1.0):
    x, y = position

    cv2.rectangle(
        frame, 
        (x,y), 
        (x + graph_width, y + graph_height), 
        (35,35,35), -1
        )
    
    cv2.putText(
        frame, 
        title, 
        (x+10, y+20), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.5, 
        (255,255,255), 
        1
        )
    cv2.putText(
        frame, 
        f"Max: {max_value:.2f}", 
        (x + graph_width + 8 , y+ 35), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.6, 
        (255,255,255),
        1
    )
    cv2.putText(
        frame, 
        "0.00", 
        (x + graph_width + 8 , y + graph_height - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255,255,255), 
        1
    )
    for i in range (1,4):

        grid_y = y + int(i * graph_height / 4)

        cv2.line(
            frame, 
            (x, grid_y), 
            (x + graph_width, grid_y), 
            (80,80,80), 
            1
        )

        if len(history) < 2:
            return
        
        points = []

        for i, value in enumerate(history):

            if value is None:
                points.append(None)
                continue

            scaled_value = max(0,min(value / max_value, 1.0))

            point_x = x + int(
                i * graph_width / max(1, len(history) - 1)
            )

            point_y = y + graph_height - int(
                scaled_value * (graph_height - 30)
            )

            points.append((point_x, point_y))

        for i in range(1, len(points)):

            if points[i - 1] is not None and points[i] is not None:
                previous_point = (
                    int( points[i - 1][0]), 
                    int( points[i - 1][1])
                )

                current_point = (
                    int(points[i][0]), 
                    int(points[i][1])
                )

                cv2.line(
                    frame, 
                    previous_point,
                    current_point, 
                    (0,255,0), 
                    2
                )

print("AI Ergonomics Platform starting...")

cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

previous_landmarks = None

shoulder_history = deque(maxlen=60)
head_history = deque(maxlen=60)
torso_history = deque(maxlen=60)

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )
    timestamp_ms = int(time.monotonic() * 1000)

    pose_result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )
    if pose_result.pose_landmarks:
        print("Person detected!")
    else:
        print("No person detected.")

    if pose_result.pose_landmarks:
       height, width, _ = frame.shape

    for pose in pose_result.pose_landmarks:
        smoothed = smooth_landmarks(pose, previous_landmarks)

        previous_landmarks = smoothed
        nose = smoothed[NOSE]
        left_ear = smoothed[LEFT_EAR]
        right_ear = smoothed[RIGHT_EAR]
        left_shoulder = smoothed[LEFT_SHOULDER]
        right_shoulder = smoothed[RIGHT_SHOULDER]

        ears_visible = (
            pose[LEFT_EAR].visibility > 0.5
            and pose[RIGHT_EAR].visibility > 0.5
        )

        shoulders_visible = (
            pose[LEFT_SHOULDER].visibility > 0.5
            and pose[RIGHT_SHOULDER].visibility > 0.5
        )

        hips_visible = (
            pose[LEFT_HIP].visibility > 0.5
            and pose[RIGHT_HIP].visibility > 0.5
        )

        torso_visible = shoulders_visible and hips_visible

        print(
                "Visibility:",
                "Left Shoulder:", pose[LEFT_SHOULDER].visibility,
                "Right Shoulder:", pose[RIGHT_SHOULDER].visibility,
                "Left Hip:", pose[LEFT_HIP].visibility,
                "Right Hip:", pose[RIGHT_HIP].visibility
            )

        if shoulders_visible:
            shoulder_difference = abs(left_shoulder[1] - right_shoulder[1])

            shoulder_width = abs(left_shoulder[0] - right_shoulder[0])

            if shoulder_width > 0.001:
                normalized_shoulder_difference = shoulder_difference / shoulder_width
            else:
                normalized_shoulder_difference = 0
        else:
            normalized_shoulder_difference = None

        shoulder_text = (
            f"Shoulder Difference: {normalized_shoulder_difference:.4f}"
            if normalized_shoulder_difference is not None
            else "Shoulder: Not visible"
        )
        
        if ears_visible:
            head_tilt = abs(left_ear[1] - right_ear[1])

            if shoulder_width > 0.001:
                normalized_head_tilt = head_tilt / shoulder_width
            else:
                normalized_head_tilt = 0
        else:
            normalized_head_tilt = None

        head_text = (
            f"Head Tilt: {normalized_head_tilt:.4f}"
            if normalized_head_tilt is not None
            else "Head Tilt: Not visible"
        )

        normalized_torso_difference = None

        if torso_visible:

            shoulder_center_x = (
                left_shoulder[0] + right_shoulder[0]
            ) / 2

            hip_center_x = (
                left_hip[0] + right_hip[0]
            ) / 2

            torso_difference = abs(
                shoulder_center_x - hip_center_x
                )

        if shoulder_width > 0.001:
            normalized_torso_difference = (
                torso_difference / shoulder_width
                )
        else:
            normalized_torso_difference = None
    else:
        normalized_torso_difference = None
        
        left_hip = smoothed[LEFT_HIP]
        right_hip = smoothed[RIGHT_HIP]

        shoulder_center_x = (left_shoulder[0] + right_shoulder[0]) / 2

        hip_center_x = (left_hip[0] + right_hip[0]) / 2

        torso_difference = abs(shoulder_center_x - hip_center_x)

        if shoulder_width > 0.001:
            normalized_torso_difference = torso_difference / shoulder_width
        else:
            normalized_torso_difference = 0

        important_landmarks = [
            left_shoulder,
            right_shoulder,
            left_hip,
            right_hip
        ]

        cv2.putText(
            frame,
            shoulder_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        ) 
        cv2.putText(
            frame,
            head_text,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        cv2.putText(
            frame,
            f"Torso Alignment: {normalized_torso_difference:.4f}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        for x, y in important_landmarks:
            pixel_x = int(x * width)
            pixel_y = int(y * height)

            cv2.circle(frame, (pixel_x, pixel_y), 8, (0, 0, 255), -1)

        for connection in POSE_CONNECTIONS:
            start_idx = connection.start
            end_idx = connection.end

            start_point = smoothed[start_idx]
            end_point = smoothed[end_idx]

            start_pos = (int(start_point[0] * width), int(start_point[1] * height))
            end_pos = (int(end_point[0] * width), int(end_point[1] * height))

            cv2.line(frame, start_pos, end_pos, (0, 255, 0), 2)

        for x, y in smoothed:
            pixel_x = int(x * width)
            pixel_y = int(y * height)

            cv2.circle(frame, (pixel_x, pixel_y), 5, (0, 255, 0), -1)
        if frame_count > 60 and frame_count % 5 == 0:

            shoulder_history.append(normalized_shoulder_difference)

            head_history.append(normalized_head_tilt)

            torso_history.append(normalized_torso_difference)

        draw_graph(
            frame, 
            shoulder_history, 
            "Shoulder Alignment", 
            (20, 240), 
            max_value = 0.25
        )

        draw_graph(
            frame, 
            head_history, 
            "Head Tilt", 
            (20, 490), 
            max_value = 0.20
        )

        draw_graph(
            frame, 
            torso_history, 
            "Torso Alignment", 
            (20, 720), 
            max_value = 0.05
        )

        frame_count += 1

    cv2.imshow("AI Ergonomics - Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

