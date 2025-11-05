import cv2
import numpy as np
import os
import math
from os import listdir

SIZE = 32
CLASS_NUMBER = 13
SIGNS = [
    "STOP", "TURN LEFT", "TURN RIGHT", "DO NOT TURN LEFT",
    "DO NOT TURN RIGHT", "ONE WAY", "SPEED LIMIT", "OTHER",
    "UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN"
]

def deskew(img):
    m = cv2.moments(img)
    if abs(m['mu02']) < 1e-2:
        return img.copy()
    skew = m['mu11'] / m['mu02']
    M = np.float32([[1, skew, -0.5 * SIZE * skew], [0, 1, 0]])
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)

class StatModel(object):
    def load(self, fn): self.model = cv2.ml.SVM_load(fn)
    def save(self, fn): self.model.save(fn)

class SVM(StatModel):
    def __init__(self, C=12.5, gamma=0.50625):
        self.model = cv2.ml.SVM_create()
        self.model.setGamma(gamma)
        self.model.setC(C)
        self.model.setKernel(cv2.ml.SVM_RBF)
        self.model.setType(cv2.ml.SVM_C_SVC)

    def train(self, samples, responses): self.model.train(samples, cv2.ml.ROW_SAMPLE, responses)
    def predict(self, samples): return self.model.predict(samples)[1].ravel()

def get_hog():
    winSize = (20, 20)
    blockSize = (10, 10)
    blockStride = (5, 5)
    cellSize = (10, 10)
    nbins = 9
    return cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

def constrastLimit(image):
    img_hist_equalized = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ch = list(cv2.split(img_hist_equalized))
    ch[0] = cv2.equalizeHist(ch[0])
    return cv2.cvtColor(cv2.merge(ch), cv2.COLOR_YCrCb2BGR)

def remove_other_color(img):
    frame = cv2.GaussianBlur(img, (3, 3), 0)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_blue = cv2.inRange(hsv, np.array([85, 30, 30]), np.array([145, 255, 255]))
    mask_white = cv2.inRange(hsv, np.array([0, 0, 100]), np.array([180, 60, 255]))
    mask_red1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([15, 255, 255]))
    mask_red2 = cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
    mask_pink = cv2.inRange(hsv, np.array([140, 30, 100]), np.array([170, 200, 255]))
    mask_red = cv2.bitwise_or(cv2.bitwise_or(mask_red1, mask_red2), mask_pink)
    mask = cv2.bitwise_or(cv2.bitwise_or(mask_blue, mask_white), mask_red)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def detect_text_region(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = roi.shape[:2]
    count = 0
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if (0.2*w < x < 0.8*w and 0.2*h < y < 0.8*h and 10 < cw < 0.6*w and 10 < ch < 0.6*h):
            count += 1
    return count > 0

class SignDetector:
    def __init__(self, model_path='traffic sign/data_svm.dat', dataset_path='traffic sign/dataset'):
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.model = SVM()
        self.hog = get_hog()
        if os.path.exists(model_path):
            try:
                print(f"[INFO] Loading existing model from {model_path}")
                self.model.load(model_path)
            except Exception as e:
                print(f"[WARN] Model load failed: {e}, retraining...")
                self.training()
        else:
            print("[INFO] Training new model...")
            self.training()
        self.roiBox, self.roiHist = None, None
        self.current_sign, self.current_text = None, ""
        self.lost_frames = 0

    def getLabel(self, data):
        if data is None or data.size == 0:
            return -1
        try:
            gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY) if len(data.shape) == 3 else data
            img = cv2.resize(gray, (SIZE, SIZE))
            img_deskewed = deskew(img)
            hog_desc = self.hog.compute(img_deskewed).reshape(1, -1)
            return int(self.model.predict(hog_desc)[0])
        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return -1

    def analyze_sign_colors(self, roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask_red1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([15, 255, 255]))
        mask_red2 = cv2.inRange(hsv, np.array([160, 50, 50]), np.array([180, 255, 255]))
        mask_pink = cv2.inRange(hsv, np.array([140, 30, 100]), np.array([170, 200, 255]))
        red_pixels = np.count_nonzero(cv2.bitwise_or(cv2.bitwise_or(mask_red1, mask_red2), mask_pink))
        mask_blue = cv2.inRange(hsv, np.array([85, 50, 50]), np.array([130, 255, 255]))
        blue_pixels = np.count_nonzero(mask_blue)
        mask_white = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 50, 255]))
        white_pixels = np.count_nonzero(mask_white)
        total = roi.shape[0] * roi.shape[1]
        return {
            'red_ratio': red_pixels / total,
            'blue_ratio': blue_pixels / total,
            'white_ratio': white_pixels / total
        }

    def localization(self, image):
        text = ""
        sign_type = -1
        best_coordinate = None
        best_score = 0
        img_clahe = constrastLimit(image)
        gray = cv2.cvtColor(img_clahe, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                                   param1=60, param2=18, minRadius=15, maxRadius=100)
        candidates = []

        if circles is not None:
            circles = np.round(circles[0, :]).astype(np.int32)
            for i in circles:
                x1, y1 = int(i[0] - i[2]), int(i[1] - i[2])
                x2, y2 = int(i[0] + i[2]), int(i[1] + i[2])
                if x1 < 0 or y1 < 0 or x2 > image.shape[1] or y2 > image.shape[0]:
                    continue
                roi = image[y1:y2, x1:x2]
                if roi.size == 0: continue
                colors = self.analyze_sign_colors(roi)
                has_text = detect_text_region(roi)
                mask = remove_other_color(roi)
                color_ratio = np.count_nonzero(mask) / mask.size
                if color_ratio > 0.15:
                    pred = self.getLabel(roi)
                    detected_type = pred
                    if colors['blue_ratio'] > 0.25 and has_text:
                        detected_type = 7  # SPEED LIMIT
                    elif colors['blue_ratio'] > 0.25 and colors['red_ratio'] < 0.10:
                        detected_type = 7
                    elif pred == 0 and (colors['red_ratio'] < 0.10 or colors['blue_ratio'] > 0.20):
                        continue
                    # --- Simple override: classify any red sign as ONE WAY ---
                    if colors['red_ratio'] > 0.15:
                        detected_type = 5  # ONE WAY
                        print("[DEBUG] Red sign forced to ONE WAY")

                    if 0 <= detected_type <= 7:
                        # --- Enhanced shape-based correction ---
                        if detected_type == 0:  # STOP (tentative)
                            aspect_ratio = roi.shape[1] / roi.shape[0]
                            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                            _, thresh = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            circularity = 0
                            if contours:
                                cnt = max(contours, key=cv2.contourArea)
                                area = cv2.contourArea(cnt)
                                perimeter = cv2.arcLength(cnt, True)
                                if perimeter > 0:
                                    circularity = 4 * np.pi * (area / (perimeter ** 2))
                            if circularity > 0.8:
                                detected_type = 5  # ONE WAY (round red sign)
                                print(f"[DEBUG] Reclassified circular red sign as ONE WAY (circularity={circularity:.2f})")
                            elif 0.6 < circularity < 0.8:
                                detected_type = 0  # STOP (octagon)
                                print(f"[DEBUG] Classified red octagonal sign as STOP (circularity={circularity:.2f})")
                            if colors['red_ratio'] < 0.20 and colors['white_ratio'] > 0.4:
                                detected_type = 5
                                print(f"[DEBUG] Reclassified based on red-white ratio as ONE WAY (R={colors['red_ratio']:.2f}, W={colors['white_ratio']:.2f})")

                        confidence_multiplier = 1.0
                        if detected_type == 0 and colors['red_ratio'] > 0.15 and colors['white_ratio'] < 0.35:
                            confidence_multiplier = 1.4
                        elif detected_type == 7 and (colors['blue_ratio'] > 0.25 or has_text):
                            confidence_multiplier = 1.5
                        elif detected_type in [1, 2] and colors['blue_ratio'] > 0.15:
                            confidence_multiplier = 1.2
                        score = color_ratio * (1 + 0.1 * i[2]) * confidence_multiplier
                        candidates.append((score, detected_type, [(x1, y1), (x2, y2)], color_ratio, colors, has_text))

        if candidates:
            candidates.sort(reverse=True, key=lambda x: x[0])
            best_score, sign_type, best_coordinate, color_ratio, colors, has_text = candidates[0]
            if sign_type == 0 and colors['blue_ratio'] > 0.25:
                sign_type = 7
            if colors['blue_ratio'] > 0.30 and has_text:
                sign_type = 7
            text = SIGNS[sign_type]
        return best_coordinate, sign_type, text

    def detect_and_track_sign(self, frame):
        overlay = frame.copy()
        coord, s_type, text = self.localization(frame)
        if s_type >= 0 and coord is not None:
            self.current_sign, self.current_text, self.lost_frames = s_type, text, 0
            (x1, y1), (x2, y2) = coord
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(overlay, text, (x1 + 5, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        else:
            self.lost_frames += 1
            if self.lost_frames > 8:
                self.current_sign, self.current_text = None, ""
        return overlay, self.current_text if self.current_sign is not None else "" 
