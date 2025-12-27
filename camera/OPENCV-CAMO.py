import cv2
import mediapipe as mp
import numpy as np

# ----------------------------
# Config
# ----------------------------
CAM_INDEX = 0
CAP_BACKEND = cv2.CAP_MSMF   # IMPORTANT: chez toi MSMF marche, DSHOW noir
W, H = 1280, 720

LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263

# --- Smoothing (EMA adaptatif) ---
smooth_vec = None
ALPHA_MIN = 0.08   # très lisse (moins de tremblement)
ALPHA_MAX = 0.35   # plus réactif (moins de latence)
MOTION_LOW = 0.002
MOTION_HIGH = 0.02

# --- Smoothing angle roll affiché (optionnel) ---
smooth_angle = None
ANGLE_ALPHA = 0.2

# ----------------------------
# Utils
# ----------------------------
def apply_rot(frame, rot):
    if rot == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame

def normalize_landmarks(coords_xyz):
    """
    Inspiré de ton get_normalized_landmarks:
    1) centrage par centroid
    2) correction roll via yeux (rotation 2D autour de Z)
    3) scale par bbox (après rotation)
    Retour: (final_coords (N,3), roll_angle_rad)
    """
    centroid = coords_xyz.mean(axis=0)
    centered = coords_xyz - centroid

    le = centered[LEFT_EYE_IDX]
    re = centered[RIGHT_EYE_IDX]
    dY = re[1] - le[1]
    dX = re[0] - le[0]
    angle = np.arctan2(dY, dX)  # roll (avant correction)

    c, s = np.cos(-angle), np.sin(-angle)
    R = np.array([[c, -s, 0],
                  [s,  c, 0],
                  [0,  0, 1]], dtype=np.float32)
    rotated = centered @ R.T

    mn = rotated.min(axis=0)
    mx = rotated.max(axis=0)
    bbox = mx - mn
    scale = float(max(bbox[0], bbox[1], 1.0))
    final = rotated / scale

    return final, angle

def render_normalized_points(points_xyz_norm, size=480):
    canvas = np.zeros((size, size, 3), dtype=np.uint8)

    pts = np.clip(points_xyz_norm[:, :2], -1.0, 1.0)
    pts_img = (pts + 1.0) * 0.5 * (size - 1)
    pts_img = pts_img.astype(np.int32)

    for (x, y) in pts_img:
        cv2.circle(canvas, (x, y), 1, (255, 255, 255), -1)

    # axes
    cv2.line(canvas, (size // 2, 0), (size // 2, size - 1), (60, 60, 60), 1)
    cv2.line(canvas, (0, size // 2), (size - 1, size // 2), (60, 60, 60), 1)
    return canvas

def bbox_stats(points_xyz_norm):
    mn = points_xyz_norm.min(axis=0)
    mx = points_xyz_norm.max(axis=0)
    d = mx - mn
    return float(d[0]), float(d[1])

def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

def adaptive_ema(prev, x):
    """
    EMA adaptatif:
    - calcule motion = mean(abs(x - prev))
    - motion faible -> alpha proche ALPHA_MIN (très lisse)
    - motion forte -> alpha proche ALPHA_MAX (réactif)
    Retour: (new_prev, alpha, motion)
    """
    motion = float(np.mean(np.abs(x - prev)))
    t = (motion - MOTION_LOW) / (MOTION_HIGH - MOTION_LOW)
    t = float(np.clip(t, 0.0, 1.0))
    alpha = ALPHA_MIN + t * (ALPHA_MAX - ALPHA_MIN)
    new_prev = (1 - alpha) * prev + alpha * x
    return new_prev, alpha, motion

# ----------------------------
# MediaPipe
# ----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ----------------------------
# Capture
# ----------------------------
cap = cv2.VideoCapture(CAM_INDEX, CAP_BACKEND)
if not cap.isOpened():
    raise RuntimeError("Impossible d’ouvrir la caméra (MSMF).")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
cap.set(cv2.CAP_PROP_FPS, 30)

rot = 0
ref_vec = None
ref_set = False

print("Touches: q quitter | r rotate 90° | n set ref | c clear ref")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    # miroir (cam front)
    frame = cv2.flip(frame, 1)

    frame = apply_rot(frame, rot)
    h, w = frame.shape[:2]

    # MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)

    vis = frame.copy()
    norm_canvas = np.zeros((480, 480, 3), dtype=np.uint8)

    if res.multi_face_landmarks:
        lms = res.multi_face_landmarks[0].landmark

        # coords pixels
        coords = np.zeros((len(lms), 3), dtype=np.float32)
        for i, p in enumerate(lms):
            coords[i, 0] = p.x * w
            coords[i, 1] = p.y * h
            coords[i, 2] = p.z * w

        # draw points mesh sur vis
        for (x, y, _) in coords:
            cv2.circle(vis, (int(x), int(y)), 1, (0, 255, 0), -1)

        # Normalisation
        norm_pts, angle = normalize_landmarks(coords)
        vec = norm_pts.flatten()

        # --- Lissage du vecteur (EMA adaptatif) ---
        if smooth_vec is None:
            smooth_vec = vec.copy()
            alpha_used = 0.0
            motion = 0.0
        else:
            smooth_vec, alpha_used, motion = adaptive_ema(smooth_vec, vec)

        vec_used = smooth_vec
        norm_pts_used = vec_used.reshape(-1, 3)

        # --- Lissage de l'angle affiché (optionnel) ---
        if smooth_angle is None:
            smooth_angle = angle
        else:
            smooth_angle = (1 - ANGLE_ALPHA) * smooth_angle + ANGLE_ALPHA * angle

        roll_deg = float(smooth_angle * 180.0 / np.pi)

        # Canvas points normalisés (lissés)
        norm_canvas = render_normalized_points(norm_pts_used, size=480)

        # Stats
        w_norm, h_norm = bbox_stats(norm_pts_used)

        dist_txt = "ref: - (press n)"
        if ref_set and ref_vec is not None:
            d = rms(vec_used, ref_vec)
            dist_txt = f"ref_rms: {d:.4f}"

        # Overlay infos
        cv2.putText(vis, f"roll(deg): {roll_deg:+.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis, f"bbox_norm w/h: {w_norm:.3f}/{h_norm:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(vis, dist_txt, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Debug smoothing (utile pour tuner)
        cv2.putText(vis, f"motion: {motion:.4f}  alpha: {alpha_used:.3f}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    else:
        cv2.putText(vis, "No face", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    cv2.imshow("FULL (Camo + mesh)", vis)
    cv2.imshow("Normalized landmarks (2D) - SMOOTHED", norm_canvas)

    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    elif k == ord('r'):
        rot = (rot + 90) % 360
    elif k == ord('n'):
        if res.multi_face_landmarks and smooth_vec is not None:
            # set ref sur la version lissée (plus stable)
            ref_vec = smooth_vec.copy()
            ref_set = True
            print("[INFO] Référence set (smoothed).")
        else:
            print("[WARN] Pas de face, ref non set.")
    elif k == ord('c'):
        ref_vec = None
        ref_set = False
        print("[INFO] Référence cleared.")

cap.release()
cv2.destroyAllWindows()
face_mesh.close()