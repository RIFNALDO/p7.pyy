import math
import cv2
import numpy as np

# ==============================
# Configuration Constants
# ==============================
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

MIN_CONTOUR_AREA = 1500      # Filters out background noise
MOVEMENT_THRESHOLD = 8       # Minimum pixel delta to register direction
MIN_SHAPE_SIZE = 20
MAX_SHAPE_SIZE = 110

# Default HSV skin-color range (adjust if lighting or skin tone requires tuning)
LOWER_SKIN = np.array([0, 20, 70], dtype=np.uint8)
UPPER_SKIN = np.array([20, 255, 255], dtype=np.uint8)

COLOR_PALETTE = [
    (0, 0, 255),     # Red
    (255, 100, 0),   # Blue
    (0, 200, 0),     # Green
    (0, 215, 255),   # Gold/Yellow
    (255, 0, 255),   # Magenta
]


def detect_direction(prev_pos, curr_pos):
    """Determines primary hand movement direction between two (x, y) points."""
    if prev_pos is None:
        return "Stationary"

    dx = curr_pos[0] - prev_pos[0]
    dy = curr_pos[1] - prev_pos[1]

    if abs(dx) < MOVEMENT_THRESHOLD and abs(dy) < MOVEMENT_THRESHOLD:
        return "Stationary"

    if abs(dx) > abs(dy):
        return "Right" if dx > 0 else "Left"
    else:
        return "Down" if dy > 0 else "Up"


def count_defects(contour):
    """
    Uses convex hull and convexity defects to estimate finger valleys.
    Returns number of deep valleys (defects).
    """
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 3:
        return 0

    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except cv2.error:
        return 0

    if defects is None:
        return 0

    deep_defects = 0
    for i in range(defects.shape[0]):
        start_idx, end_idx, far_idx, depth = defects[i, 0]
        start = tuple(contour[start_idx][0])
        end = tuple(contour[end_idx][0])
        far = tuple(contour[far_idx][0])

        # Side lengths of triangle formed by start, end, and farthest valley point
        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        if b == 0 or c == 0:
            continue

        # Law of cosines to find interior angle at 'far' point
        cos_angle = max(-1.0, min(1.0, (b * b + c * c - a * a) / (2 * b * c)))
        angle_deg = math.degrees(math.acos(cos_angle))

        # Deep finger gaps have acute angles (< 85 deg) and sufficient depth
        if angle_deg < 85.0 and depth > 1200:
            deep_defects += 1

    return deep_defects


def classify_gesture(contour):
    """
    Classifies hand contour into 'Open Hand', 'Thumbs Up', or 'Tracking'.
    """
    area = cv2.contourArea(contour)
    if area <= 0:
        return "No Gesture"

    # Aspect ratio of bounding box helps spot an upright thumb vs spread palm
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = h / float(w) if w > 0 else 1.0

    # Solidity = contour area / convex hull area
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / float(hull_area) if hull_area > 0 else 0.0

    defects = count_defects(contour)

    if defects >= 3:
        return "Open Hand"
    if defects <= 1 and aspect_ratio > 1.25 and solidity < 0.88:
        return "Thumbs Up"
    return "Tracking"


def compute_shape_size(contour_area):
    """Maps contour area to circle radius (closer hand -> larger area -> larger shape)."""
    clamped = max(3000.0, min(45000.0, float(contour_area)))
    ratio = (clamped - 3000.0) / (45000.0 - 3000.0)
    return int(MIN_SHAPE_SIZE + ratio * (MAX_SHAPE_SIZE - MIN_SHAPE_SIZE))


def draw_status_overlay(img, status_text, direction, gesture, draw_mode, shape_size):
    """Draws clean HUD telemetry onto the frame."""
    cv2.putText(img, f"Status: {status_text}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(img, f"Move: {direction}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(img, f"Gesture: {gesture}", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(
        img,
        f"Draw Mode: {'ON' if draw_mode else 'OFF'} | Size: {shape_size}px",
        (12, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 200, 100),
        2,
    )
    cv2.putText(
        img,
        "Keys: 'q' Quit | 'c' Clear Lines",
        (12, img.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 220, 220),
        1,
    )


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open webcam. Check camera connection or index.")
        return

    shape_x = CAMERA_WIDTH // 2
    shape_y = CAMERA_HEIGHT // 2
    shape_size = 50
    color_idx = 0
    draw_mode = False

    prev_center = None
    prev_gesture = "None"
    drawn_points = []  # Stores (pt1, pt2, color) segments

    print("Gesture Control started. Press 'q' to quit, 'c' to clear drawn lines.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to capture image frame from webcam.")
                break

            # Mirror view for natural left/right interaction
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Smooth image slightly before HSV conversion to reduce sensor noise
            blurred = cv2.GaussianBlur(frame, (7, 7), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

            mask = cv2.inRange(hsv, LOWER_SKIN, UPPER_SKIN)
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,