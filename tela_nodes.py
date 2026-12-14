import base64
import http.client
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
RETRY_BUDGET_S = 30.0
RETRY_BACKOFF_INITIAL_S = 0.25
RETRY_BACKOFF_MAX_S = 2.0


def _http_request(url, method="GET", body=None, content_type=None, timeout=600, retry_budget_s=0.0):
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    deadline = time.monotonic() + float(retry_budget_s)
    delay_s = RETRY_BACKOFF_INITIAL_S
    while True:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"tela serve HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                raise RuntimeError(f"tela serve unreachable at {url}: {reason}") from exc
            time.sleep(min(delay_s, remaining_s))
            delay_s = min(delay_s * 2.0, RETRY_BACKOFF_MAX_S)


def _json_request(url, method="GET", payload=None, timeout=600, retry_budget_s=0.0):
    raw = json.dumps(payload).encode("utf-8") if payload is not None else None
    _, data = _http_request(
        url,
        method=method,
        body=raw,
        content_type="application/json" if raw else None,
        timeout=timeout,
        retry_budget_s=retry_budget_s,
    )
    return json.loads(data.decode("utf-8"))


def _lora_choices():
    try:
        import folder_paths
        names = folder_paths.get_filename_list("loras")
    except Exception:
        names = []
    return ["(startup default)", "none"] + names


def _lora_options(lora, lora_strength, extra_options):
    """Per-request tela LoRA/sampler overrides via the serve `options` channel
    (tela docs: startup --lora persists unless `lora=none` comes first).
    extra_options = whitespace-separated key=value tokens (sampler=...,
    knots=..., shift=...) forwarded verbatim."""
    opts = []
    l = (lora or "").strip()
    if l and l != "(startup default)":
        opts.append("lora=none")
        if l.lower() != "none":
            opts.append(f"lora={l}:{float(lora_strength):g}:fold")
    opts.extend(t for t in (extra_options or "").split() if t)
    return opts


def _post_payload(url, payload, timeout=600):
    # tela serve rejects some options over HTTP (quant/lora/model depending on build). The 400 names the
    # offending key in its message; drop just that token (from payload["options"] or top level) and retry.
    import re as _re

    while True:
        try:
            return _json_request(url, method="POST", payload=payload, timeout=timeout)
        except RuntimeError as exc:
            msg = str(exc)
            name = None
            body = {}
            try:
                body = json.loads(msg.split("400: ", 1)[1])
            except Exception:
                pass
            m = _re.search(r"(?:option|unknown option) '([^']+)' is not allowed", msg)
            if not m:
                m = _re.search(r"unknown option '([^']+)'", msg)
            if m:
                name = m.group(1)
            if not (msg.startswith("tela serve HTTP 400")):
                raise
            opts = payload.get("options")
            if name and isinstance(opts, list):
                kept = [o for o in opts if o.split("=", 1)[0].strip() != name]
                if kept != opts:
                    payload["options"] = kept or None
                    if not kept:
                        payload.pop("options")
                    print(f"tela serve rejected option {name!r} over HTTP — dropped that token, retrying")
                    continue
            param = body.get("error", {}).get("param") if isinstance(body, dict) else None
            if param and param in payload and param != "options":
                payload.pop(param)
                print(f"tela serve rejected field {param!r} over HTTP — dropped it, retrying")
                continue
            raise


def _delete_video_job(base, job_id):
    try:
        _http_request(f"{base}/v1/videos/{job_id}", method="DELETE", timeout=10)
    except Exception:
        pass


def _frame_to_data_uri(arr):
    import numpy as np
    from PIL import Image

    rgb = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tensor_to_data_uri(image_tensor):
    arr = image_tensor[0].detach().cpu().numpy() if hasattr(image_tensor, "detach") else image_tensor[0]
    return _frame_to_data_uri(arr)


try:  # ComfyUI-native VIDEO object so the output wires into SaveVideo/CreateVideo etc.
    from comfy_api.input_impl import VideoFromFile as _VideoFromFile
except Exception:  # older ComfyUI without VIDEO io type
    _VideoFromFile = None


def _guess_mime(path):
    base = path.replace("\\", "/").rsplit("/", 1)[-1]
    if ":" in base:  # strip ":0.92mp"-style suffix, but not Windows drive colons
        base = base.split(":", 1)[0]
    ext = os.path.splitext(base)[1].lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".flac":
        return "audio/flac"
    if ext in (".m4a", ".aac"):
        return "audio/mp4"
    if ext == ".ogg":
        return "audio/ogg"
    return "image/png"


def _ref_entry_to_data_uri(entry, field="ref_paths"):
    """One `--ref` entry: local path (optionally with :0.92mp-style suffix) or data:/http(s): URI."""
    entry = entry.strip()
    if not entry:
        return None
    if entry.startswith(("data:", "http://", "https://")):
        return entry
    m = entry.rsplit(":", 1)
    path, suffix = entry, ""
    if len(m) == 2 and "." not in m[1] and m[1].lower().endswith(("mp", "x", "px")) or (len(m) == 2 and m[1][:1].isdigit() and "." in m[0]):
        path, suffix = m[0], ":" + m[1]
    path = path.replace("\\", "/")
    if not os.path.isfile(path):
        if not os.path.splitext(path)[1] and "/" not in path and "\\" not in path:
            raise RuntimeError(
                f"tela {field}: {path!r} is not a file — plain text in this field is taken as a "
                f"file path (ComfyUI input dir or absolute); leave it empty when the media comes "
                f"from a connected input port"
            )
        raise RuntimeError(f"tela {field}: file not found: {path}")
    with open(path, "rb") as fp:
        uri = f"data:{_guess_mime(path)};base64," + base64.b64encode(fp.read()).decode("ascii")
    return uri + suffix  # suffix after data-URI: ignored if unsupported, honored if parsed


def _audio_obj_to_wav_data_uri(audio_obj):
    """ComfyUI AUDIO dict {waveform [B,C,N], sample_rate} -> 16-bit PCM wav data-URI."""
    import wave

    import numpy as np

    # ComfyUI AUDIO is a Mapping-like: plain dict, or lazy Mapping (VHS LazyAudioMap etc.)
    from collections.abc import Mapping

    if isinstance(audio_obj, Mapping):
        wf, sr = audio_obj["waveform"], int(audio_obj.get("sample_rate") or 44100)
    else:
        wf, sr = audio_obj.waveform, int(getattr(audio_obj, "sample_rate", 44100))
    arr = wf.detach().cpu().numpy() if hasattr(wf, "detach") else np.asarray(wf)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype("<i2")  # [C,N]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(int(arr.shape[0]))
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.T.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _collect_refs(ref_image, ref_paths):
    refs = []
    if ref_image is not None:
        import numpy as np

        arr = ref_image.detach().cpu().numpy() if hasattr(ref_image, "detach") else np.asarray(ref_image)
        for i in range(arr.shape[0]):
            refs.append(_frame_to_data_uri(arr[i]))
    for line in (ref_paths or "").replace(";", "\n").splitlines():
        uri = _ref_entry_to_data_uri(line)
        if uri:
            refs.append(uri)
    return refs


def _png_bytes_to_tensor(png_bytes):
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


# tela serve hardcodes stage progress (encode 5-15, sample 18-85, decode 86-99,
# apps/tela/serve/http.cpp relay_progress) — but measured wall time on our box runs
# ~8% encode / 72% sampling / 20% decode (turbo8 512x288x38f: enc 0s dit 4.2s vae 1.4s;
# canvas edit 25f: enc 2s sample 18s decode 4.7s). The raw numbers therefore hang at
# 86% through decode and jump 0->15 on warm encodes. Remap to wall-clock fractions.
_TELA_WALL_PTS = ((0, 0), (5, 3), (15, 8), (18, 10), (85, 80), (86, 82), (95, 94), (100, 100))


def _tela_wall_pct(serve_pct):
    pts = _TELA_WALL_PTS
    for (s0, w0), (s1, w1) in zip(pts, pts[1:]):
        if serve_pct <= s1:
            span = (s1 - s0) or 1.0
            return w0 + (serve_pct - s0) / span * (w1 - w0)
    return 100.0


# ---------------- tela edit extensions (canvas / mask / facefix) ----------------

def _get_ffmpeg_exe():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("tela nodes: ffmpeg not found (imageio_ffmpeg missing and not on PATH)")
        return exe


def _file_data_uri(path, mime="video/mp4"):
    with open(path, "rb") as fp:
        return f"data:{mime};base64," + base64.b64encode(fp.read()).decode("ascii")


def _count_video_frames(path):
    try:
        import imageio_ffmpeg

        n = 0
        with imageio_ffmpeg.read_frames(path) as gen:
            for _ in gen:
                n += 1
        if n > 0:
            return n
    except Exception:
        pass
    ff = _get_ffmpeg_exe()
    out = subprocess.run([ff, "-i", path, "-map", "0:v:0", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    tail = out.rsplit("frame=", 1)[-1]
    return int(tail.split("fps")[0].strip()) if "fps" in tail[:20] else 0


def _inpaint_frames_target(n):
    # tela serve inpaint (canvas present) only accepts canvas frame counts ≡ 5 (mod 17):
    # 5, 22, 39, 56, ... (H3 video VAE temporal stride 16 + 1 anchor frame). Pick the nearest
    # legal count; the caller trims or freeze-frames the canvas to match.
    if n < 5:
        return 5
    target = 5 + 17 * int(round((n - 5) / 17.0))
    if target != n and abs(target - n) >= 3:
        print(f"tela: canvas has {n} frames — snapping to {target} (serve inpaint accepts 5+17k: 5, 22, 39, ...)")
    return target



def _match_frame_count(t, n):
    """torch tensor [N,...] trimmed or padded (repeat last frame) to exactly n."""
    have = int(t.shape[0])
    if have == n:
        return t
    if have > n:
        return t[:n]
    import torch

    return torch.cat([t, t[-1:].expand((n - have,) + tuple(t.shape[1:]))], dim=0)


def _fit_canvas_file_frames(path, target, avail):
    """Rewrite a canvas clip to exactly `target` frames: cut, or freeze-clone the last frame."""
    fd, tmp = tempfile.mkstemp(suffix=".mp4", prefix="tela_fit_")
    os.close(fd)
    ff = _get_ffmpeg_exe()
    pad = max(0, target - avail)
    cmd = [ff, "-y", "-v", "error", "-i", path]
    if pad:
        cmd += ["-vf", f"tpad=stop_mode=clone:stop_frames={pad}"]
    cmd += ["-frames:v", str(target), "-an", tmp]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not (os.path.isfile(tmp) and os.path.getsize(tmp) > 0):
        raise RuntimeError(f"tela: fitting canvas to {target} frames failed: {proc.stderr.decode(errors='replace')[:200]}")
    return tmp


def _write_mp4(frames_u8, path, fps=24.0, crf="16"):
    """frames_u8: iterable of HxWx3 uint8 ndarray. Streams rawvideo into ffmpeg."""
    import numpy as np

    gen = iter(frames_u8)
    first = np.ascontiguousarray(next(gen))
    h, w = first.shape[:2]
    if h % 2 or w % 2:  # libx264 yuv420p wants even dims
        h -= h % 2
        w -= w % 2
        first = first[:h, :w]
    ff = _get_ffmpeg_exe()
    proc = subprocess.Popen(
        [ff, "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(float(fps)), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE)
    proc.stdin.write(first.tobytes())
    for frame in gen:
        frame = np.ascontiguousarray(frame)
        if frame.shape[0] >= h and frame.shape[1] >= w:
            frame = frame[:h, :w]
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mp4 encode failed rc={proc.returncode}")
    return h, w


def _image_tensor_to_temp_mp4(image_tensor, fps, tag="canvas"):
    import numpy as np

    arr = image_tensor.detach().cpu().numpy() if hasattr(image_tensor, "detach") else np.asarray(image_tensor)
    frames = ((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    path = os.path.join(tempfile.gettempdir(), f"tela_{tag}.mp4")
    _write_mp4(iter(frames), path, fps=fps)
    return path, int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])


def _mask_tensor_to_temp_mp4(mask_tensor, target_wh, invert, tag="mask"):
    import numpy as np
    from PIL import Image

    arr = mask_tensor.detach().cpu().numpy() if hasattr(mask_tensor, "detach") else np.asarray(mask_tensor)
    if arr.ndim == 2:  # single frame -> replicate across time later via canvas count
        arr = arr[None, ...]
    # mask shape: [N,H,W] (or [1,H,W]); tela semantics: white=regenerate, black=keep.
    m = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if invert:
        m = 255 - m
    w, h = target_wh
    path = os.path.join(tempfile.gettempdir(), f"tela_{tag}.mp4")

    def scaled():
        for i in range(m.shape[0]):
            img = Image.fromarray(m[i], mode="L")
            if (img.width, img.height) != (w, h):
                img = img.resize((w, h), Image.NEAREST)
            g = np.asarray(img, dtype=np.uint8)
            yield np.dstack([g, g, g])
    _write_mp4(scaled(), path, fps=24.0, crf="12")
    return path


# ---------------- nodes ----------------

class TelaImageRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 8, "tooltip": "0 = inherit from canvas/latent"}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 8, "tooltip": "0 = inherit from canvas/latent"}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "lora": (_lora_choices(), {"default": "(startup default)", "tooltip": "Per-request tela LoRA loaded by tela serve (from models/loras; restart ComfyUI to rescan). Selection replaces any startup --lora (sends lora=none first). 'none' = run bare."}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "extra_options": ("STRING", {"default": "", "tooltip": "Whitespace-separated tela overrides passed to serve options, e.g. sampler=euler shift=6/3 knots=1.4,1.1,0.8,0.4. Turbo-LoRA recipe for the undistilled ref2va base: Pika 6-step / anyflow2 4-step loras + steps=6/4."}),
                "ref_image": ("IMAGE", {"tooltip": "Reference image(s). Batch N frames = <Picture 1..N>."}),
                "ref_paths": ("STRING", {"multiline": True, "default": "", "tooltip": "One ref per line: local path (suffix like :0.92mp allowed) or data:/http: URI. Appended after ref_image batch. Reference as <Picture N> in the prompt."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"
    CATEGORY = "tela"

    def render(self, server_url, prompt, width, height, seed, steps, cfg, model="", quant="", lora="", lora_strength=1.0, extra_options="", ref_image=None, ref_paths=""):
        base = server_url.rstrip("/")
        payload = {"prompt": prompt, "size": f"{int(width)}x{int(height)}", "seed": int(seed), "response_format": "b64_json"}
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if model.strip():
            payload["model"] = model.strip()
        if quant.strip():
            payload["quant"] = quant.strip()
        opts = _lora_options(lora, lora_strength, extra_options)
        if opts:
            payload["options"] = opts
        refs = _collect_refs(ref_image, ref_paths)
        endpoint = "/v1/images/generations"
        if len(refs) == 1:
            payload["image"] = refs[0]
            endpoint = "/v1/images/edits"
        elif len(refs) > 1:
            payload["refs"] = refs
        resp = _post_payload(base + endpoint, payload)
        png_bytes = base64.b64decode(resp["data"][0]["b64_json"])
        return (_png_bytes_to_tensor(png_bytes),)


class TelaVideoRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 736, "min": 0, "max": 4096, "step": 8, "tooltip": "0 = inherit from canvas/latent"}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 8, "tooltip": "0 = inherit from canvas/latent"}),
                "frames": ("INT", {"default": 73, "min": -1, "max": 1024, "tooltip": "0 or -1 = inherit canvas frame count"}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "audio": (["generate", "forced", "none"], {"default": "generate"}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "lora": (_lora_choices(), {"default": "(startup default)", "tooltip": "Per-request tela LoRA loaded by tela serve (from models/loras; restart ComfyUI to rescan). Selection replaces any startup --lora (sends lora=none first). 'none' = run bare."}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "extra_options": ("STRING", {"default": "", "tooltip": "Whitespace-separated tela overrides passed to serve options, e.g. sampler=euler shift=6/3 knots=1.4,1.1,0.8,0.4. Turbo-LoRA recipe for the undistilled ref2va base: Pika 6-step / anyflow2 4-step loras + steps=6/4."}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "poll_interval_s": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 10.0, "step": 0.1}),
                "output_path": ("STRING", {"default": ""}),
                "ref_image": ("IMAGE", {"tooltip": "Reference image(s). Batch N frames = <Picture 1..N>. Combine with <Video K> via ref_paths."}),
                "ref_paths": ("STRING", {"multiline": True, "default": "", "tooltip": "One ref per line: local path/image or .mp4 video (suffix like :0.92mp allowed) or data:/http: URI. Referenced as <Picture N>/<Video K> in the prompt."}),
                "audio_in": ("AUDIO", {"tooltip": "Audio tensor from LoadAudio/LoadVideo = <Audio 1> for tela generation (audio_paths lines are numbered after it). Use with audio=generate/forced."}),
                "audio_paths": ("STRING", {"multiline": True, "default": "", "tooltip": "One audio file per line (wav/mp3/flac/m4a or data:/http: URI) = <Audio 1..M> voice/soundtrack refs. Use with audio=generate/forced; tela ignores them when audio=none."}),
                "keep_canvas_audio": (["false", "true"], {"default": "false", "tooltip": "Remux the canvas_path clip's own soundtrack onto the result (latent/tensor canvas carries no audio)"}),
                "latent": ("LATENT", {"tooltip": "Direct latent input (e.g. VAEEncode of your source video). Takes precedence over canvas IMAGE; node decodes with the wired `vae` (same MiniMax H3 Video VAE) and re-encodes inside tela. 0 for width/height = inherit its size."}),
                "vae": ("VAE", {"tooltip": "Must be the same MiniMax H3 Video VAE that produced the latent"}),
                "canvas": ("IMAGE", {
                    "tooltip": "Input video frames edited in latent space (unmasked regions stay locked at anchor ~0.999). White mask regions regenerate."}),
                "canvas_path": ("STRING", {"default": "", "tooltip": "Alternative to canvas input: local .mp4 path"}),
                "canvas_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05}),
                "mask": ("MASK", {"tooltip": "White = regenerate, black = keep (luma-based). Must match canvas dims; resized if not."}),
                "mask_path": ("STRING", {"default": ""}),
                "mask_invert": (["false", "true"], {"default": "false"}),
                "facefix": (["false", "true"], {
                    "default": "false",
                    "tooltip": "Crop the mask bbox, render the crop at high detail (3-7x faster), feather it back. Requires mask."}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "file_path")
    FUNCTION = "render"
    OUTPUT_NODE = True
    CATEGORY = "tela"

    def render(self, server_url, prompt, width, height, frames, seed, audio, model="", quant="", lora="", lora_strength=1.0, extra_options="",
               steps=0, cfg=0.0, poll_interval_s=0.5, output_path="", ref_image=None, ref_paths="",
               audio_in=None, audio_paths="", keep_canvas_audio="false",
               latent=None, vae=None,
               canvas=None, canvas_path="", denoise=1.0, mask=None, mask_path="",
               mask_invert="false", facefix="false", canvas_fps=24.0):
        base = server_url.rstrip("/")
        payload = {"prompt": prompt, "seed": int(seed), "audio": audio}
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if model.strip():
            payload["model"] = model.strip()
        if quant.strip():
            payload["quant"] = quant.strip()
        opts = _lora_options(lora, lora_strength, extra_options)
        if opts:
            payload["options"] = opts
        refs = _collect_refs(ref_image, ref_paths)
        audio_refs = [_audio_obj_to_wav_data_uri(audio_in)] if audio_in is not None else []
        audio_refs += [u for u in (_ref_entry_to_data_uri(l, "audio_paths") for l in (audio_paths or "").replace(";", "\n").splitlines()) if u]
        if audio_refs:
            payload["refs"] = refs + audio_refs
        elif len(refs) == 1:
            payload["input_reference"] = refs[0]
        elif len(refs) > 1:
            payload["refs"] = refs

        if latent is not None:
            if vae is None:
                raise RuntimeError("tela: `latent` needs the same MiniMax H3 Video VAE wired into `vae`")
            import nodes

            samples = latent["samples"] if isinstance(latent, dict) else latent.samples
            want_c = getattr(vae, "latent_channels", None)
            if want_c and samples.shape[1] != want_c:
                raise RuntimeError(f"tela: latent has {samples.shape[1]} channels, but this H3 video VAE expects {want_c} "
                                   f"(EmptyLatentImage is a 4-channel SD dummy — encode real pixels with VAEEncode + the same VAE instead)")
            if samples.ndim == 4:  # EmptyLatentImage/VAEEncode give [B,C,h,w]; H3 video VAE decode wants [B,C,T,h,w]
                latent = {"samples": samples[:, :, None]}
            elif samples.ndim == 5 and samples.shape[2] > 1 and (frames is None or int(frames) < 0):
                # frame-batched latents [B,C,T,h,w] (one latent per source frame): stitch into one clip
                s5 = samples.permute(2, 1, 0, 3, 4).reshape(1, samples.shape[1], -1, samples.shape[3], samples.shape[4])
                latent = {"samples": s5}
            canvas = nodes.VAEDecode().decode(vae=vae, samples=latent)[0]
        canvas_wh = None
        if canvas is not None:
            avail = int(canvas.shape[0]) if canvas.dim() == 4 else 1
            want = avail if (frames is None or int(frames) <= 0) else min(int(frames), avail)
            canvas = _match_frame_count(canvas, _inpaint_frames_target(want))
            tmp, n, h, w = _image_tensor_to_temp_mp4(canvas, canvas_fps, "canvas")
            frames = n  # exact quantized count serve received
            canvas_wh = (w, h)
            payload["canvas"] = _file_data_uri(tmp)
        elif canvas_path.strip():
            canvas_wh = None
            src = canvas_path.strip()
            avail = _count_video_frames(src)
            if avail > 0:
                want = avail if (frames is None or int(frames) <= 0) else min(int(frames), avail)
                target = _inpaint_frames_target(want)
                if target != avail:
                    src = _fit_canvas_file_frames(src, target, avail)
                frames = target
            payload["canvas"] = _file_data_uri(src)

        if facefix == "true" and not (mask is not None or mask_path.strip()):
            raise RuntimeError("tela facefix requires a mask (tensor input or mask_path)")
        mask_wh = canvas_wh
        if mask is not None:
            if mask_wh is None and canvas_path.strip():
                import imageio_ffmpeg
                rdr = imageio_ffmpeg.read_frames(canvas_path.strip())
                _meta = next(rdr)
                mask_wh = tuple(int(x) for x in _meta["size"])  # (w,h)
            if mask_wh is None and int(width) > 0 and int(height) > 0:
                mask_wh = (int(width), int(height))
            if mask_wh is None:
                raise RuntimeError("tela: mask has no target size — connect canvas/latent/canvas_path, or set width & height > 0")
            if canvas_wh is None and not canvas_path.strip() and latent is None:
                raise RuntimeError("tela: mask needs a canvas video — serve rule is `--mask requires --canvas`; wire your source frames into `canvas` (or use latent/canvas_path)")
            if isinstance(frames, int) and int(frames) > 0:
                mask = _match_frame_count(mask, int(frames))  # mask must be frame-aligned with the canvas
            tmp = _mask_tensor_to_temp_mp4(mask, mask_wh, mask_invert == "true")
            payload["mask"] = _file_data_uri(tmp)
        elif mask_path.strip():
            payload["mask"] = _file_data_uri(mask_path.strip())

        if facefix == "true":
            payload["facefix"] = True
        size_explicit = int(width) > 0 and int(height) > 0
        if canvas is not None or canvas_path.strip():
            if denoise < 1.0:
                payload["denoise"] = float(denoise)
            if size_explicit:
                payload["size"] = f"{int(width)}x{int(height)}"
            elif canvas_wh is not None:
                payload["size"] = f"{canvas_wh[0]}x{canvas_wh[1]}"
            # width/height = 0 with path canvas: serve derives from the clip
        elif size_explicit:
            payload["size"] = f"{int(width)}x{int(height)}"
        else:
            raise RuntimeError("tela: set width and height (0 = auto-inherit only works with canvas/latent)")
        if frames is not None and int(frames) >= 0:
            payload["frames"] = int(frames)

        job = _post_payload(base + "/v1/videos", payload)
        job_id = job["id"]
        nsteps = int(steps) if steps and int(steps) > 0 else 0
        pbar_total = nsteps + 1 if nsteps else 100
        pbar = None
        try:
            from comfy.utils import ProgressBar
            pbar = ProgressBar(pbar_total)
        except Exception:
            pass
        last_val, last_stage, last_step = -1, "", -1
        t_queued = time.time()
        last_qlog = -1
        while job.get("status") in ("queued", "in_progress"):
            time.sleep(float(poll_interval_s))
            job = _json_request(f"{base}/v1/videos/{job_id}", retry_budget_s=RETRY_BUDGET_S)
            if job.get("status") == "queued":
                qsec = int(time.time() - t_queued)
                if qsec >= 5 and qsec // 5 != last_qlog:
                    print(f"tela job {job_id}: queued {qsec}s (serve is rendering another job)")
                    last_qlog = qsec // 5
                continue
            waited = time.time() - t_queued
            if waited > 10:
                print(f"tela job {job_id}: started after {waited:.0f}s waiting in queue")
                t_queued = time.time()
            raw = job.get("progress")
            try:
                sp = int(float(raw) * (100.0 if float(raw) <= 1.0 else 1.0))
            except (TypeError, ValueError):
                sp = None
            if sp is not None:
                if nsteps:
                    # KSampler-style: one tick per step, final tick reserved for VAE decode.
                    # serve maps sampling to progress 18..85 (apps/tela/serve/http.cpp).
                    if sp < 16:
                        stage, val = "encoding", 0
                    elif sp < 86:
                        stage = "sampling"
                        val = max(0, min(nsteps, int((sp - 18) / 67.0 * nsteps)))
                    else:
                        stage, val = "decoding", nsteps + 1
                else:
                    stage = "encoding" if sp < 16 else "sampling" if sp < 86 else "decoding"
                    val = int(round(_tela_wall_pct(sp)))
                show_step = nsteps and stage == "sampling" and val != last_step
                if stage != last_stage or show_step:
                    suffix = f" step {val}/{nsteps}" if (nsteps and stage == "sampling") else f" ({sp}%)"
                    print(f"tela job {job_id}: {stage}{suffix}")
                    last_stage = stage
                    if nsteps and stage == "sampling":
                        last_step = val
                if pbar is not None and val >= last_val:
                    try:
                        pbar.update_absolute(val, pbar_total)
                        last_val = val
                    except Exception:
                        pbar = None
        if pbar is not None:
            try:
                pbar.update_absolute(pbar_total, pbar_total)
            except Exception:
                pass
        if job.get("status") != "completed":
            if job.get("status") == "failed":
                _delete_video_job(base, job_id)
            err = (job.get("error") or {}).get("message", "unknown error")
            raise RuntimeError(f"tela video job {job_id} failed: {err}")
        _, mp4_bytes = _http_request(f"{base}/v1/videos/{job_id}/content", retry_budget_s=RETRY_BUDGET_S)

        out_file = output_path.strip() or os.path.join(tempfile.gettempdir(), f"{job_id}.mp4")
        parent = os.path.dirname(os.path.abspath(out_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_file, "wb") as fp:
            fp.write(mp4_bytes)
        if keep_canvas_audio == "true" and canvas_path.strip() and os.path.isfile(canvas_path.strip()):
            tmp = out_file + ".audiotmp.mp4"
            proc = subprocess.run(
                [_get_ffmpeg_exe(), "-y", "-v", "error", "-i", out_file, "-i", canvas_path.strip(),
                 "-map", "0:v:0", "-map", "1:a:0?", "-c", "copy", "-shortest", tmp],
                capture_output=True)
            if proc.returncode == 0 and os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
                os.replace(tmp, out_file)
            elif os.path.isfile(tmp):
                os.remove(tmp)
        _delete_video_job(base, job_id)
        return (_VideoFromFile(out_file) if _VideoFromFile is not None else out_file, out_file)


NODE_CLASS_MAPPINGS = {
    "OSMImageRender": TelaImageRender,
    "OSMVideoRender": TelaVideoRender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OSMImageRender": "OSM Image Render",
    "OSMVideoRender": "OSM Video Render (edit)",
}
