import cv2
import numpy as np

def make_coordinates(image, line_parameters):
    try:
        slope, intercept = line_parameters
    except TypeError:
        slope, intercept = 0.001, 0

    if not np.isfinite(slope) or not np.isfinite(intercept):
        slope, intercept = 0.001, 0

    y1 = image.shape[0]
    y2 = int(y1 * (3 / 5))

    if slope == 0:
        slope = 0.001

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    left_fit, right_fit = [], []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)

            if x1 == x2:
                continue

            parameters = np.polyfit((x1, x2), (y1, y2), 1)
            slope, intercept = parameters
            if not np.isfinite(slope) or not np.isfinite(intercept):
                continue
            if abs(slope) < 0.2:
                continue

            if slope < 0:
                left_fit.append((slope, intercept))
            else:
                right_fit.append((slope, intercept))

    left_fit_average = np.average(left_fit, axis=0) if left_fit else None
    right_fit_average = np.average(right_fit, axis=0) if right_fit else None

    left_line = make_coordinates(image, left_fit_average)
    right_line = make_coordinates(image, right_fit_average)

    return np.array([left_line, right_line])


def canny(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # ✅ Lower thresholds to detect faint lanes
    edges = cv2.Canny(blur, 30, 100)
    return edges


def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            if x1 != 0 or y1 != 0 or x2 != 0 or y2 != 0:
                if (0 <= x1 < image.shape[1] and 0 <= y1 < image.shape[0]
                        and 0 <= x2 < image.shape[1] and 0 <= y2 < image.shape[0]):
                    # ✅ Thicker blue lines
                    cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 12)
    return line_image


def region_of_interest(image):
    height, width = image.shape[0], image.shape[1]
    # ✅ Wider and slightly higher ROI for better lane capture
    polygons = np.array([
        [(int(width * 0.1), height),
         (int(width * 0.9), height),
         (int(width * 0.5), int(height * 0.55))]
    ])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons.astype(np.int32), 255)
    return cv2.bitwise_and(image, mask)


def process_lanes(frame):
    try:
        lane_image = np.copy(frame)
        canny_img = canny(lane_image)
        cropped_image = region_of_interest(canny_img)
        lines = cv2.HoughLinesP(
            cropped_image, 2, np.pi / 180, 100,
            np.array([]), minLineLength=40, maxLineGap=5
        )

        line_image = np.zeros_like(frame)
        if lines is not None:
            averaged_lines = average_slope_intercept(lane_image, lines)
            if averaged_lines is not None:
                line_image = display_lines(lane_image, averaged_lines)
        return line_image
    except Exception:
        return np.zeros_like(frame)
