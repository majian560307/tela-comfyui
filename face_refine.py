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
SWAPPER_PATH = os.path.join(_MODELS, "facerestore_models", "inswapper_128.onnx")
ARCFACE_PATH = os.path.join(_MODELS, "facerestore_models", "arcface_w600k_r50.onnx")

# ArcFace 112-pt 5-landmark template. facefusion (which exported these ONNXes) uses
# 'arcface_112_v2' — NOT insightface's default; the mouth row differs by ~5px and
# inswapper fakes visibly misfit if you use the wrong one.
_ARCFACE_112 = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
# facefusion's inswapper target warp uses the distinct 'arcface_128' template
# (same Y rows, narrower eye spread) — NOT arcface_112_v2 scaled up.
_ARCFACE_128 = np.array(
    [[46.2946, 51.6963], [81.5318, 51.5014], [64.0252, 71.7366],
     [49.5493, 92.3655], [78.7299, 92.2041]], dtype=np.float32)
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


def _feather(size):
    """Soft ellipse feather mask, scaled from the 512-space reference."""
    if size not in _FEATHER_CACHE:
        s = size / 512.0
        m = np.zeros((size, size), np.uint8)
        cv2.ellipse(m, (int(256 * s), int(285 * s)),
                    (max(3, int(170 * s)), max(3, int(185 * s))), 0, 0, 360, 255, -1)
        k = max(3, int(121 * s)) | 1
        m = cv2.GaussianBlur(m, (k, k), 0)
        _FEATHER_CACHE[size] = m.astype(np.float32)[:, :, None] / 255.0
    return _FEATHER_CACHE[size]


def _color_transfer(src, dst):
    """Mean-only LAB transfer: pull dst's color onto src (kills GPEN/inswapper drift).
    Mean-only: matching std would flatten detail contrast on blurry sources."""
    size = src.shape[0]
    s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float64)
    d = cv2.cvtColor(dst, cv2.COLOR_RGB2LAB).astype(np.float64)
    core = _feather(size)[:, :, 0] > 0.9
    if core.sum() < 100:
        core = np.ones((size, size), bool)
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
    m_full = cv2.warpAffine(_feather(512), Minv, (w, h))[:, :, None]
    # destination-side smoothing keeps the feather band proportional to the face's
    # real size in the frame (a fixed 512-space feather turns into a hard ring on tiny faces)
    sc = float(np.sqrt(abs(np.linalg.det(M[:2, :2])))) or 1.0
    sig = max(0.6, min(6.0, 25.6 / sc))
    m_full = cv2.GaussianBlur(m_full, (0, 0), sig)[..., None]
    a = (m_full * float(strength)).clip(0, 1)
    rgb_frame[:] = rgb_frame * (1 - a) + out_full * a


_SESSIONS = {}


def _session(path):
    if path not in _SESSIONS:
        _SESSIONS[path] = ort.InferenceSession(path, providers=_providers())
    return _SESSIONS[path]


def _swapper():
    return _session(SWAPPER_PATH)


def compute_embedding(rgb_img):
    """Largest face in the reference frame -> 512-d embedding for inswapper."""
    model = _session(ARCFACE_PATH)
    boxes, kps_all, _ = _detect_rgb(rgb_img, 640, 0.3)
    if len(boxes) == 0:
        return None
    i = int(np.argmax([max(b[2] - b[0], b[3] - b[1]) for b in boxes]))
    M, _ = cv2.estimateAffinePartial2D(kps_all[i], _ARCFACE_112)
    crop = cv2.warpAffine(rgb_img, M, (112, 112), borderMode=cv2.BORDER_REFLECT)
    blob = ((crop.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    return model.run(None, {model.get_inputs()[0].name: blob})[0].reshape(-1)


_SWAPPER_W = [None]


def _swapper_initializer():
    """facefusion: inswapper wants embedding @ (last onnx initializer) / ||emb||."""
    if _SWAPPER_W[0] is None:
        import onnx
        m = onnx.load(SWAPPER_PATH)
        _SWAPPER_W[0] = onnx.numpy_helper.to_array(m.graph.initializer[-1]).astype(np.float32)
    return _SWAPPER_W[0]


def _swap_face(rgb_frame, kps, emb, strength, model):
    """inswapper_128: target aligned face + source embedding -> identity-pasted face.
    Exact facefusion face_swapper recipe: arcface_128 warp, RGB [0,1] (mean 0/std 1),
    embedding @ last-onnx-initializer / ||emb||, output *255."""
    h, w = rgb_frame.shape[:2]
    M, _ = cv2.estimateAffinePartial2D(kps, _ARCFACE_128)
    if M is None:
        return 0
    crop = cv2.warpAffine(rgb_frame, M, (128, 128), borderMode=cv2.BORDER_REFLECT)
    blob = crop.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    W = _swapper_initializer()
    e = emb.reshape(1, -1) @ W
    e = (e / np.linalg.norm(e)).astype(np.float32)
    feeds = {i.name: a for i, a in zip(model.get_inputs(), [blob, e])}
    fake = model.run(None, feeds)[0][0]
    fake = (fake * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    fake = _color_transfer(crop, fake)
    Minv = cv2.invertAffineTransform(M)
    out_full = cv2.warpAffine(fake, Minv, (w, h))
    m_full = cv2.warpAffine(_feather(128), Minv, (w, h))[:, :, None]
    sc = float(np.sqrt(abs(np.linalg.det(M[:2, :2])))) or 1.0
    sig = max(0.6, min(6.0, 6.4 / sc))
    m_full = cv2.GaussianBlur(m_full, (0, 0), sig)[..., None]
    a = (m_full * float(strength)).clip(0, 1)
    rgb_frame[:] = rgb_frame * (1 - a) + out_full * a
    return 1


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


class OSMFaceSwap:
    """Force one identity onto detected faces: SCRFD detect -> inswapper_128 swap.
    Reference = an IMAGE (first frame's largest face). Optional MASK selects which
    faces get the identity (white = swap); without mask, `select` decides."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "reference": ("IMAGE",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "det_size": ([320, 640, 960], {"default": 640}),
                "select": (["all", "largest"], {"default": "all"}),
                "min_face_px": ("INT", {"default": 8, "min": 4, "max": 1024}),
                "max_faces": ("INT", {"default": 20, "min": 1, "max": 200}),
                "det_thresh": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "faces_swapped")
    FUNCTION = "run"
    CATEGORY = "tela"

    def run(self, images, reference, strength, det_size, select, min_face_px,
            max_faces, det_thresh, mask=None):
        for p, miss in ((SWAPPER_PATH, "inswapper_128"), (ARCFACE_PATH, "arcface_w600k_r50")):
            if not os.path.exists(p):
                raise FileNotFoundError(f"{miss} not found: {p}")
        if strength <= 0:
            return (images, 0)
        ref = (reference[0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        emb = compute_embedding(ref)
        if emb is None:
            print("[OSMFaceSwap] no face found in reference — passthrough")
            return (images, 0)
        model = _swapper()
        total = 0
        out_frames = []
        for b in range(images.shape[0]):
            frame = (images[b].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            boxes, kps_all, scores = _detect_rgb(frame, int(det_size), float(det_thresh))
            mask_b = None
            if mask is not None:
                mask_b = mask[min(b, mask.shape[0] - 1)].cpu().numpy()
            order = np.argsort(-(boxes[:, 2] - boxes[:, 0])) if len(boxes) else []
            n = 0
            for idx in order:
                bw, bh = boxes[idx][2] - boxes[idx][0], boxes[idx][3] - boxes[idx][1]
                if min(bw, bh) < float(min_face_px):
                    continue
                if mask_b is not None:
                    cx = int(np.clip((boxes[idx][0] + boxes[idx][2]) / 2, 0, mask_b.shape[1] - 1))
                    cy = int(np.clip((boxes[idx][1] + boxes[idx][3]) / 2, 0, mask_b.shape[0] - 1))
                    if float(mask_b[cy, cx]) < 0.5:
                        continue
                if _swap_face(frame, kps_all[idx], emb, strength, model):
                    n += 1
                if select == "largest":
                    break
                if n >= int(max_faces):
                    break
            total += n
            out_frames.append(torch.from_numpy(frame.astype(np.float32) / 255.0))
        return (torch.stack(out_frames), total)


NODE_CLASS_MAPPINGS = {"OSMFaceRefine": OSMFaceRefine, "OSMFaceSwap": OSMFaceSwap}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OSMFaceRefine": "OSM Face Refine (GPEN)",
    "OSMFaceSwap": "OSM Face Swap (inswapper)",
}
