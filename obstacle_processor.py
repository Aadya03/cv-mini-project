import cv2
import numpy as np

def make_chunks(EdgeArray, size_of_chunk):
    chunks = []
    for i in range(0, len(EdgeArray), size_of_chunk):
        chunks.append(EdgeArray[i:i + size_of_chunk])
    return chunks

def process_obstacles(frame):
    line_mask = np.zeros_like(frame)
    contour_mask = np.zeros_like(frame)

    img_edgerep = frame.copy()
    blur = cv2.bilateralFilter(img_edgerep, 9, 40, 40)
    edges = cv2.Canny(blur, 50, 100)

    img_edgerep_h = img_edgerep.shape[0] - 1
    img_edgerep_w = img_edgerep.shape[1] - 1
    StepSize = 5

    EdgeArray = []
    for j in range(0, img_edgerep_w, StepSize):
        pixel = (j, img_edgerep_h)
        for i in range(img_edgerep_h - 5, 0, -1):
            if edges.item(i, j) == 255:
                pixel = (j, i)
                break
        EdgeArray.append(pixel)

    # Draw green edge lines
    for x in range(len(EdgeArray) - 1):
        cv2.line(line_mask, EdgeArray[x], EdgeArray[x + 1], (0, 255, 0), 1)

    # Draw contours (red)
    img_contour = frame.copy()
    blurred_frame = cv2.bilateralFilter(img_contour, 9, 75, 75)
    gray = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 106, 255, 1)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_mask, contours, -1, (0, 0, 255), 2)

    number_of_chunks = 3
    if not EdgeArray:
        obstacle_overlay_mask = cv2.addWeighted(line_mask, 1, contour_mask, 1, 0)
        return obstacle_overlay_mask, "Forward"

    size_of_chunk = int(len(EdgeArray) / number_of_chunks)
    if size_of_chunk == 0:
        obstacle_overlay_mask = cv2.addWeighted(line_mask, 1, contour_mask, 1, 0)
        return obstacle_overlay_mask, "Forward"

    chunks = make_chunks(EdgeArray, size_of_chunk)

    if len(chunks) < number_of_chunks:
         obstacle_overlay_mask = cv2.addWeighted(line_mask, 1, contour_mask, 1, 0)
         return obstacle_overlay_mask, "Forward"

    # --- Directional logic ---
    def avg_y(chunk):
        return np.average([y for (_, y) in chunk]) if chunk else img_edgerep_h

    avg_y_left = avg_y(chunks[0])
    avg_y_center = avg_y(chunks[1])
    avg_y_right = avg_y(chunks[2])

    # Lower y = obstacle is higher up (farther away)
    # Higher y = obstacle is closer to the camera (danger)
    danger_threshold = img_edgerep_h * 0.75

    # Determine if obstacles are near
    left_blocked = avg_y_left > danger_threshold
    center_blocked = avg_y_center > danger_threshold
    right_blocked = avg_y_right > danger_threshold

    if center_blocked:
        if left_blocked and right_blocked:
            direction = "OBSTACLE AHEAD"
        elif left_blocked and not right_blocked:
            direction = "Move right"
        elif right_blocked and not left_blocked:
            direction = "Move left"
        else:
            # Choose the side with more free space (higher avg_y = closer)
            direction = "Move left" if avg_y_right > avg_y_left else "Move right"
    else:
        direction = "Forward"

    obstacle_overlay_mask = cv2.addWeighted(line_mask, 1, contour_mask, 1, 0)
    return obstacle_overlay_mask, direction
