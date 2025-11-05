import cv2
import numpy as np
import lane_processor
import obstacle_processor
from sign_processor import SignDetector


def get_final_decision(obstacle_command, sign_name):
    """Master decision logic."""
    # 1️⃣ Traffic Sign priority
    if "STOP" in sign_name:
        return "DECISION: STOP (Sign)"
    if "TURN LEFT" in sign_name and "DO NOT" not in sign_name:
        return "DECISION: TURN LEFT (Sign)"
    if "TURN RIGHT" in sign_name and "DO NOT" not in sign_name:
        return "DECISION: TURN RIGHT (Sign)"

    # 2️⃣ Obstacle avoidance
    if "Move left" in obstacle_command:
        return "DECISION: AVOID LEFT (Obstacle)"
    if "Move right" in obstacle_command:
        return "DECISION: AVOID RIGHT (Obstacle)"
    if "OBSTACLE AHEAD" in obstacle_command:
        return "DECISION: STOP (Obstacle)"

    # 3️⃣ Lane following (default)
    return "DECISION: FORWARD (Lane)"


def main():
    video_source = 'MVI_1049.avi'  # or 0 for webcam
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {video_source}")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    playback_speed = 3.0
    print(f"[INFO] Original video FPS: {original_fps:.2f}")
    print(f"[INFO] Playback speed: {playback_speed}x faster")

    try:
        sign_tracker = SignDetector(
            model_path='traffic sign/data_svm.dat',
            dataset_path='traffic sign/dataset'
        )
    except Exception as e:
        print(f"[ERROR] Could not initialize SignDetector: {e}")
        sign_tracker = None

    print("[INFO] Starting video processing... Press 'q' to quit.")

    # Wait time for display (controls visual playback speed)
    wait_time = max(1, int(1000 / (original_fps * playback_speed)))

    frame_count = 0
    last_sign_name = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream.")
            break

        frame_count += 1

        # ✅ Resize once for consistent speed (no frame skipping)
        frame = cv2.resize(frame, (640, 480))

        # 1️⃣ Lane processing
        lane_lines_mask = lane_processor.process_lanes(frame.copy())

        # 2️⃣ Obstacle processing
        obstacle_overlay_mask, obstacle_command = obstacle_processor.process_obstacles(frame.copy())

        # 3️⃣ Sign detection (every frame — smooth real-time)
        if sign_tracker:
            final_frame, sign_name = sign_tracker.detect_and_track_sign(frame.copy())
            last_sign_name = sign_name
        else:
            final_frame = frame.copy()
            sign_name = last_sign_name

        # 4️⃣ Combine overlays
    
        # ✅ Draw obstacles first, lanes on top (so blue lines stay visible)
        final_frame = cv2.addWeighted(final_frame, 1, obstacle_overlay_mask, 0.5, 0)
        final_frame = cv2.addWeighted(final_frame, 1, lane_lines_mask, 0.8, 0)


        # 5️⃣ Decision logic
        final_decision = get_final_decision(obstacle_command, sign_name)

        # 6️⃣ Draw information overlay
        cv2.rectangle(final_frame, (0, 0), (640, 70), (0, 0, 0), -1)
        cv2.putText(final_frame, f"Lanes: Detected", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(final_frame, f"Obstacle: {obstacle_command}",
                    (160, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(final_frame, f"Sign: {sign_name if sign_name else 'None'}",
                    (450, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 1)
        cv2.putText(final_frame, final_decision,
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(final_frame, f"{playback_speed}x",
                    (600, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # 7️⃣ Display
        cv2.imshow("Self-Driving View", final_frame)

        key = cv2.waitKey(wait_time) & 0xFF
        if key in [ord('q'), 27]:
            print("[INFO] Exiting video processing.")
            break
        elif key in [ord('+'), ord('=')]:
            playback_speed += 0.5
            wait_time = max(1, int(1000 / (original_fps * playback_speed)))
            print(f"[INFO] Speed increased to {playback_speed}x")
        elif key in [ord('-'), ord('_')]:
            playback_speed = max(0.5, playback_speed - 0.5)
            wait_time = max(1, int(1000 / (original_fps * playback_speed)))
            print(f"[INFO] Speed decreased to {playback_speed}x")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
