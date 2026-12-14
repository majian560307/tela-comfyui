"""OSM Face Refine: detect small/blurry faces (SCRFD) and restore them (GPEN-BFR-512)
as a pure post-processing pass over ComfyUI IMAGE batches.

Zero torch dependencies: ONNX Runtime (DirectML GPU on Windows, CPU fallback) + OpenCV.
Designed for tela/H3 wide shots where distant faces only get ~15 pixels and diffusion
cannot invent detail that the canvas never allocated.
"""

import os

import cv2
import numpy as np
import onnxruntime as ort
import torch

try:
    import folder_paths  # ComfyUI
    _MODELS = folder_paths.models_dir
except Exception:  # headless testing
    _MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "models")

SCRFD_PATH = os.path.join(_MODELS, "facedetection", "scrfd_2.5g.onnx")
GPEN_PATH = os.path.join(_MODELS, "facerestore_models", "GPEN-BFR-512.onnx")

# ArcFace 112-pt 5-landmark template, scaled to GPEN's 512px aligned face.
_ARCFACE_112 = np.array(
    [[38.2946, 51.6963], [73.5318, 49.2463], [56.0, 68.5213],
     [41.5493, 87.7736], [70.7272, 87.7736]], dtype=np.float32)
_TMPL_512 = _ARCFACE_112 * (512.0 / 112.0)

_DET_SESSIONS = {}
_RESTORE = [None]


def _providers():
    avail = ort.get_available_providers()
    for pref in ("DmlExecutionProvider", "CUDAExecutionProvider"):
        if pref in avail:
            return [pref, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _scrfd(det_size):
    key = (SCRFD_PATH, det_size)
    if key not in _DET_SESSIONS:
        _DET_SESSIONS[key] = ort.InferenceSession(SCRFD_PATH, providers=_providers())
    return _DET_SESSIONS[key]


def _gpen():
    if _RESTORE[0] is None:
        _RESTORE[0] = ort.InferenceSession(GPEN_PATH, providers=_providers())
    return _RESTORE[0]


def _nms(boxes, scores, thresh=0.35):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= thresh]
    return np.array(keep, dtype=np.int64)


def _detect_rgb(rgb, det_size, thresh):
    """SCRFD-2.5G (simplified export) on an RGB uint8 frame. Returns (boxes[n,4] xyxy, kps[n,5,2], scores[n]).
    Outputs are per-stride flat [N,K] rows, anchors already expanded (2 per grid cell)."""
    h0, w0 = rgb.shape[:2]
    sess = _scrfd(det_size)
    inp = sess.get_inputs()[0]
    blob = cv2.resize(rgb, (det_size, det_size)).astype(np.float32)
    blob = (blob - 127.5) / 127.5
    outs = sess.run(None, {inp.name: blob.transpose(2, 0, 1)[None]})
    scores_l, bbox_l, kps_l = outs[0:3], outs[3:6], outs[6:9]
    boxes, kps_all, scores = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        n = scores_l[i].shape[0]
        if n == 0:
            continue
        gh = det_size // stride
        # cell index c interleaved with anchor index a: row = cell*2 + a
        cell = np.arange(n) // 2
        gx, gy = cell % gh, cell // gh
        ac = (np.stack([gx, gy], axis=1).astype(np.float32) + 0.5) * stride
        s = scores_l[i].reshape(-1)
        pos = np.where(s > thresh)[0]
        if len(pos) == 0:
            continue
        cx, cy = ac[pos, 0], ac[pos, 1]
        b = bbox_l[i][pos] * stride
        box = np.stack([cx - b[:, 0], cy - b[:, 1], cx + b[:, 2], cy + b[:, 3]], axis=1)
        k = kps_l[i][pos].reshape(-1, 5, 2) * stride + ac[pos][:, None]
        boxes.append(box)
        kps_all.append(k)
        scores.append(s[pos])
    if not boxes:
        return np.zeros((0, 4)), np.zeros((0, 5, 2)), np.zeros(0)
    boxes = np.concatenate(boxes).astype(np.float32)
    kps_all = np.concatenate(kps_all).astype(np.float32)
    scores = np.concatenate(scores).astype(np.float32)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, det_size)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, det_size)
    keep = _nms(boxes, scores)
    boxes, kps_all, scores = boxes[keep], kps_all[keep], scores[keep]
    # map det input coords back to original frame
    sx, sy = w0 / det_size, h0 / det_size
    boxes = boxes * [sx, sy, sx, sy]
    kps_all = kps_all * np.array([sx, sy], dtype=np.float32)
    return boxes, kps_all, scores


_FEATHER_CACHE = {}


def _feather_512():
    if "m" not in _FEATHER_CACHE:
        m = np.zeros((512, 512), np.uint8)
        cv2.ellipse(m, (256, 285), (170, 185), 0, 0, 360, 255, -1)
        m = cv2.GaussianBlur(m, (121, 121), 0)
        _FEATHER_CACHE["m"] = m.astype(np.float32)[:, :, None] / 255.0
    return _FEATHER_CACHE["m"]


def _color_transfer(src, dst):
    """Reinhard LAB transfer: pull dst's color stats onto src (kill GPEN's pink/orange drift)."""
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float64)
    d = cv2.cvtColor(dst, cv2.COLOR_RGB2LAB).astype(np.float64)
    core = _feather_512()[:, :, 0] > 0.9
    if core.sum() < 100:
        core = np.ones((512, 512), bool)
    # mean-only: matching std would flatten GPEN's detail contrast on blurry sources
    for ch in (0, 1, 2):
        ms, md = s[:, :, ch][core].mean(), d[:, :, ch][core].mean()
        d[:, :, ch] = d[:, :, ch] - md + ms
    return cv2.cvtColor(np.clip(d, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _restore_face(rgb_frame, kps, strength, model):
    h, w = rgb_frame.shape[:2]
    M, _ = cv2.estimateAffinePartial2D(kps, _TMPL_512)
    if M is None:
        return
    face = cv2.warpAffine(rgb_frame, M, (512, 512), borderMode=cv2.BORDER_REFLECT)
    # verified numerically: this GPEN export expects RGB in [0,1] (BGR feeding yields cyan skin)
    inp = face.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = model.run(None, {model.get_inputs()[0].name: inp})[0][0]
    out = (out.transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    out = _color_transfer(face, out)
    Minv = cv2.invertAffineTransform(M)
    out_full = cv2.warpAffine(out, Minv, (w, h))
    m_full = cv2.warpAffine(_feather_512(), Minv, (w, h))[:, :, None]
    # destination-side smoothing keeps the feather band proportional to the face's
    # real size in the frame (a fixed 512-space feather turns into a hard ring on tiny faces)
    sc = float(np.sqrt(abs(np.linalg.det(M[:2, :2])))) or 1.0
    sig = max(0.6, min(6.0, 25.6 / sc))
    m_full = cv2.GaussianBlur(m_full, (0, 0), sig)[..., None]
    a = (m_full * float(strength)).clip(0, 1)
    rgb_frame[:] = rgb_frame * (1 - a) + out_full * a


class OSMFaceRefine:
    """Face super-resolution pass for whole frames: SCRFD detect -> GPEN-BFR-512 restore.
    Complements diffusion generators (tela/H3): fixes faces that got too few pixels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "det_size": ([320, 640, 960], {"default": 640}),
                "min_face_px": ("INT", {"default": 8, "min": 4, "max": 1024}),
                "max_faces": ("INT", {"default": 20, "min": 1, "max": 200}),
                "det_thresh": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "faces_restored")
    FUNCTION = "run"
    CATEGORY = "tela"

    def run(self, images, strength, det_size, min_face_px, max_faces, det_thresh, mask=None):
        if not os.path.exists(SCRFD_PATH):
            raise FileNotFoundError(f"SCRFD not found: {SCRFD_PATH}")
        if not os.path.exists(GPEN_PATH):
            raise FileNotFoundError(f"GPEN not found: {GPEN_PATH}")
        if strength <= 0:
            return (images, 0)
        batch = int(images.shape[0])
        model = _gpen()
        total = 0
        out_frames = []
        for b in range(batch):
            frame = (images[b].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)  # RGB
            boxes, kps_all, scores = _detect_rgb(frame, int(det_size), float(det_thresh))
            mask_b = None
            if mask is not None:
                mi = min(b, mask.shape[0] - 1)
                mask_b = mask[mi].cpu().numpy()
            n = 0
            # smallest faces first: distant faces are the whole point of this node
            for idx in np.argsort(boxes[:, 2] - boxes[:, 0]) if len(boxes) else []:
                bw = boxes[idx][2] - boxes[idx][0]
                bh = boxes[idx][3] - boxes[idx][1]
                if min(bw, bh) < float(min_face_px):
                    continue
                if mask_b is not None:
                    cx, cy = int((boxes[idx][0] + boxes[idx][2]) / 2), int((boxes[idx][1] + boxes[idx][3]) / 2)
                    cx, cy = np.clip(cx, 0, mask_b.shape[1] - 1), np.clip(cy, 0, mask_b.shape[0] - 1)
                    if float(mask_b[cy, cx]) < 0.5:
                        continue
                _restore_face(frame, kps_all[idx], strength, model)
                n += 1
                if n >= int(max_faces):
                    break
            total += n
            out_frames.append(torch.tensor(frame.astype(np.float32) / 255.0))  # noqa: F821
        return (torch.stack(out_frames), total)  # noqa: F821


NODE_CLASS_MAPPINGS = {"OSMFaceRefine": OSMFaceRefine}
NODE_DISPLAY_NAME_MAPPINGS = {"OSMFaceRefine": "OSM Face Refine (GPEN)"}
