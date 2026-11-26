"""AirCanvas: gesture drawing + CNN shape beautification (hybrid CNN + geometry, classifies the ink you SEE).

Needs: pip install opencv-python mediapipe torch numpy
Run (local machine with a webcam):  python aircanvas.py   (press q to quit, c to clear)

Gestures (checked in this order):
  pinch (thumb tip + index tip close)  -> draw
  open palm (all 5 fingers extended)   -> erase
  pointing (only index extended)       -> select colour / press "Modify Shape" (hover ~0.5 s, fires once per hover)

Workflow: draw a shape (any number of pinches), then hover on "Modify Shape".
On every press a white outline shows what was analysed and debug_last.png is saved.
"""
import math

import cv2
import mediapipe as mp
import numpy as np
import torch

from train_shape_cnn import CLASSES, ShapeCNN

W, H = 1280, 720
PALETTE = [  # BGR, drawn as boxes on the right edge
    ((0, 0, 255), "RED"), ((255, 200, 0), "BLUE"), ((0, 200, 0), "GREEN"),
    ((0, 255, 255), "YELLOW"), ((255, 255, 255), "WHITE"),
]
BOX = 90
PALETTE_BOXES = [(W - BOX - 10, 20 + i * (BOX + 10), W - 10, 20 + i * (BOX + 10) + BOX) for i in range(5)]
MODIFY_BTN = (20, 20, 220, 70)
PANEL = (20, H - 300, 320, H - 20)   # "Corrected shape" area (bottom-left)
PINCH_RATIO = 0.35      # pinch distance / hand size
SMOOTH_ALPHA = 0.5      # exponential smoothing of the fingertip
CONF_THRESH = 0.6       # reject low-confidence predictions
DWELL_FRAMES = 12
THICKNESS = 6
ERASE_RADIUS = 45
MIN_SPAN = 40           # ignore ink blobs smaller than this many pixels
MERGE_KERNEL = 15       # joins pieces of a shape whose pinch broke mid-way
GEO_SIGMA = 0.12        # tolerance of the geometric matcher (smaller = stricter)
DEBUG_FRAMES = 90

# Ideal (rect_fit, tri_fit, circ_fit) per class:
#   rect_fit = hull area / min-area-rectangle area
#   tri_fit  = hull area / min-enclosing-triangle area
#   circ_fit = hull area / min-enclosing-circle area
GEO_IDEAL = {
    "circle":   (0.785, 0.605, 0.97),
    "hexagon":  (0.750, 0.667, 0.83),
    "square":   (0.950, 0.500, 0.64),
    "triangle": (0.500, 0.950, 0.41),
}


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def fingers_extended(lm):
    tips, pips = [8, 12, 16, 20], [6, 10, 14, 18]
    up = [lm[t][1] < lm[p][1] for t, p in zip(tips, pips)]
    thumb = dist(lm[4], lm[17]) > dist(lm[3], lm[17])
    return [thumb] + up


def pinch_ratio(lm):
    hand_size = max(dist(lm[0], lm[9]), dist(lm[5], lm[17])) + 1e-6
    return dist(lm[4], lm[8]) / hand_size


def classify_gesture(lm):
    if pinch_ratio(lm) < PINCH_RATIO:
        return "draw"
    ext = fingers_extended(lm)
    if all(ext):
        return "erase"
    if ext[1] and not any(ext[2:]):
        return "select"
    return "none"


def in_box(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


# ----------------------------------------------------------------------------- shape analysis
def extract_shape(recent):
    """recent: uint8 mask of ink drawn since the last Modify. Returns the mask of the main shape, or None."""
    merged = cv2.dilate(recent, np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8))
    cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for c in cnts:
        _, _, w, h = cv2.boundingRect(c)
        if max(w, h) < MIN_SPAN:
            continue
        area = cv2.contourArea(cv2.convexHull(c))   # a stray line has ~no hull area, a real shape does
        if area > best_area:
            best, best_area = c, area
    if best is None:
        return None
    blob = np.zeros_like(recent)
    cv2.drawContours(blob, [best], -1, 255, -1)
    return cv2.bitwise_and(blob, recent)


def geometric_probs(pts):
    """pts: float32 (N, 2) ink pixels. Scores their convex hull against the four ideal shapes."""
    hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.float32))
    area = cv2.contourArea(hull)
    if area < 1 or len(hull) < 3:
        return np.full(len(CLASSES), 1.0 / len(CLASSES), np.float32)
    (_, (rw, rh), _) = cv2.minAreaRect(hull)
    rect_fit = area / max(rw * rh, 1e-6)
    tri_area, _ = cv2.minEnclosingTriangle(hull)
    tri_fit = area / max(tri_area, 1e-6)
    _, r = cv2.minEnclosingCircle(hull)
    circ_fit = area / max(math.pi * r * r, 1e-6)
    sig = np.array([min(rect_fit, 1.0), min(tri_fit, 1.0), min(circ_fit, 1.0)], np.float32)
    d2 = np.array([np.sum((sig - np.array(GEO_IDEAL[c], np.float32)) ** 2) for c in CLASSES], np.float32)
    logits = -d2 / (2 * GEO_SIGMA ** 2)
    p = np.exp(logits - logits.max())
    return p / p.sum()


def to_quickdraw(blob, x0, y0, x1, y1):
    """Crop the ink, scale (aspect kept) so the longer side is 26 px, top-left aligned, ~2 px strokes -> 28x28 float."""
    crop = blob[y0:y1 + 1, x0:x1 + 1]
    span = max(crop.shape[0], crop.shape[1])
    want = max(THICKNESS, int(span / 13))            # stroke width that becomes ~2 px at 28x28
    k = want - THICKNESS + 1
    if k > 1:
        crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    s = 26.0 / span
    rw, rh = max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))
    small = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
    img = np.zeros((28, 28), np.uint8)
    img[1:1 + min(rh, 27), 1:1 + min(rw, 27)] = small[:27, :27]
    return img.astype(np.float32) / 255.0


class ShapeDetector:
    def __init__(self, weights="shape_cnn.pt"):
        self.model = ShapeCNN()
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.eval()

    def predict(self, blob):
        """blob: uint8 mask of one shape. Returns (name|None, conf, info, bbox, cnn_img)."""
        ys, xs = np.nonzero(blob)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        step = max(1, len(xs) // 4000)
        pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float32)
        p_geo = geometric_probs(pts)
        img = to_quickdraw(blob, x0, y0, x1, y1)
        with torch.no_grad():
            p_cnn = torch.softmax(self.model(torch.from_numpy(img)[None, None]), 1)[0].numpy()
        eps = 0.02   # soft veto: an expert that is wrong with 0% cannot single-handedly decide
        p = (p_geo + eps) ** 0.6 * (p_cnn + eps) ** 0.4
        p = p / p.sum()
        top = int(p.argmax())
        info = (f"{CLASSES[top]} {p[top]:.2f} | cnn: " + " ".join(f"{c[:3]}={v:.2f}" for c, v in zip(CLASSES, p_cnn)) +
                " | geo: " + " ".join(f"{c[:3]}={v:.2f}" for c, v in zip(CLASSES, p_geo)))
        return (CLASSES[top] if p[top] >= CONF_THRESH else None), float(p[top]), info, (x0, y0, x1, y1), img


def save_debug(blob, bbox, cnn_img, info):
    x0, y0, x1, y1 = bbox
    vis = cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 1)
    side = cv2.resize((cnn_img * 255).astype(np.uint8), (280, 280), interpolation=cv2.INTER_NEAREST)
    vis[10:290, 10:290] = cv2.cvtColor(side, cv2.COLOR_GRAY2BGR)
    cv2.putText(vis, "CNN input", (12, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(vis, info[:110], (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite("debug_last.png", vis)


# ----------------------------------------------------------------------------- rendering
def draw_perfect_shape(canvas, name, bbox, color, thickness):
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    w, h = x1 - x0, y1 - y0
    if name == "circle":
        cv2.circle(canvas, (cx, cy), int((w + h) / 4), color, thickness)
    elif name == "square":
        if 0.8 <= w / max(h, 1) <= 1.25:
            s = int((w + h) / 4)
            cv2.rectangle(canvas, (cx - s, cy - s), (cx + s, cy + s), color, thickness)
        else:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness)
    elif name == "triangle":
        tri = np.array([[cx, y0], [x0, y1], [x1, y1]], np.int32)
        cv2.polylines(canvas, [tri], True, color, thickness)
    elif name == "hexagon":
        r = (w + h) / 4
        hexa = np.array([[cx + r * math.cos(math.pi / 3 * i), cy + r * math.sin(math.pi / 3 * i)]
                         for i in range(6)], np.int32)
        cv2.polylines(canvas, [hexa], True, color, thickness)


def draw_result_panel(out, result):
    x0, y0, x1, y1 = PANEL
    cv2.rectangle(out, (x0, y0), (x1, y1), (40, 40, 40), -1)
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), 2)
    cv2.putText(out, "Corrected shape", (x0 + 10, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if result is None:
        return
    name, w, h, col, conf = result
    pw, ph = (x1 - x0) - 50, (y1 - y0) - 90
    k = min(pw / max(w, 1), ph / max(h, 1))
    bw, bh = w * k, h * k
    cx, cy = (x0 + x1) / 2, y0 + 45 + ph / 2
    bbox = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
    draw_perfect_shape(out, name, bbox, col, THICKNESS)
    cv2.putText(out, f"{name} ({conf:.2f})", (x0 + 10, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


def main():
    detector = ShapeDetector()
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                                     min_tracking_confidence=0.7)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    canvas = np.zeros((H, W, 3), np.uint8)      # everything you see
    recent = np.zeros((H, W), np.uint8)         # only ink drawn since the last successful Modify
    color = PALETTE[0][0]
    prev_pt, smooth = None, None
    dwell_target, dwell_count, fired = None, 0, False
    status, result = "", None
    debug_cnt, debug_left = None, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        gesture, tip, ratio = "none", None, -1.0
        if res.multi_hand_landmarks:
            lm = [(int(p.x * W), int(p.y * H)) for p in res.multi_hand_landmarks[0].landmark]
            gesture = classify_gesture(lm)
            ratio = pinch_ratio(lm)
            raw = lm[8]
            smooth = raw if smooth is None else (int(SMOOTH_ALPHA * raw[0] + (1 - SMOOTH_ALPHA) * smooth[0]),
                                                 int(SMOOTH_ALPHA * raw[1] + (1 - SMOOTH_ALPHA) * smooth[1]))
            tip = smooth

        # --- draw (writes to the visible canvas AND the recent-ink layer) ---
        if gesture == "draw" and tip:
            if prev_pt:
                cv2.line(canvas, prev_pt, tip, color, THICKNESS)
                cv2.line(recent, prev_pt, tip, 255, THICKNESS)
            prev_pt = tip
        else:
            prev_pt = None
        if gesture != "draw" and gesture != "select":
            smooth = smooth if gesture != "none" else None

        # --- erase (open palm: erase around palm centre) ---
        if gesture == "erase" and res.multi_hand_landmarks:
            cv2.circle(canvas, lm[9], ERASE_RADIUS, (0, 0, 0), -1)
            cv2.circle(recent, lm[9], ERASE_RADIUS, 0, -1)

        # --- select (hover to press; each press fires once until the finger leaves the target) ---
        if gesture == "select" and tip:
            target = None
            for i, b in enumerate(PALETTE_BOXES):
                if in_box(tip, b):
                    target = ("color", i)
            if in_box(tip, MODIFY_BTN):
                target = ("modify", 0)
            if target == dwell_target and target is not None:
                if not fired:
                    dwell_count += 1
            else:
                dwell_target, dwell_count, fired = target, 0, False
            if dwell_count == DWELL_FRAMES and not fired:
                fired = True
                kind, i = target
                if kind == "color":
                    color = PALETTE[i][0]
                elif kind == "modify":
                    blob = extract_shape(recent)
                    if blob is None:
                        status = "draw a shape first"
                    else:
                        name, conf, info, bbox, cnn_img = detector.predict(blob)
                        print(info)
                        save_debug(blob, bbox, cnn_img, info)
                        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        debug_cnt, debug_left = cnts, DEBUG_FRAMES
                        if name:
                            result = (name, bbox[2] - bbox[0], bbox[3] - bbox[1], color, conf)
                            status = f"{name} ({conf:.2f})"
                            recent[:] = 0
                        else:
                            status = f"not sure ({conf:.2f})"
        else:
            dwell_target, dwell_count, fired = None, 0, False

        # --- compose ---
        mask = canvas.any(axis=2)
        out = frame.copy()
        out[mask] = canvas[mask]
        if debug_left > 0:              # white outline = the ink the detector actually analysed
            cv2.drawContours(out, debug_cnt, -1, (255, 255, 255), 1)
            debug_left -= 1
        cv2.rectangle(out, MODIFY_BTN[:2], MODIFY_BTN[2:], (60, 60, 60), -1)
        cv2.putText(out, "Modify Shape", (MODIFY_BTN[0] + 10, MODIFY_BTN[1] + 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for (c, _), b in zip(PALETTE, PALETTE_BOXES):
            cv2.rectangle(out, b[:2], b[2:], c, -1)
        draw_result_panel(out, result)
        cv2.putText(out, f"{gesture}  pinch={ratio:.2f} (<{PINCH_RATIO} draws)  {status}", (240, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if tip:
            cv2.circle(out, tip, 8, color, -1)
        cv2.imshow("AirCanvas", cv2.resize(out, (960, 540)))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            canvas[:] = 0
            recent[:] = 0
            result = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
