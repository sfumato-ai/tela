import base64
import http.client
import io
import json
import os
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


def _delete_video_job(base, job_id):
    try:
        _http_request(f"{base}/v1/videos/{job_id}", method="DELETE", timeout=10)
    except Exception:
        pass


def _tensor_to_data_uri(image_tensor):
    import numpy as np
    from PIL import Image

    arr = image_tensor[0].detach().cpu().numpy() if hasattr(image_tensor, "detach") else image_tensor[0]
    rgb = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _png_bytes_to_tensor(png_bytes):
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


class TelaImageRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "1024x1024"}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "ref_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"
    CATEGORY = "tela"

    def render(self, server_url, prompt, size, seed, steps, cfg, model="", quant="", ref_image=None):
        base = server_url.rstrip("/")
        payload = {"prompt": prompt, "size": size, "seed": int(seed), "response_format": "b64_json"}
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if model.strip():
            payload["model"] = model.strip()
        if quant.strip():
            payload["quant"] = quant.strip()
        endpoint = "/v1/images/generations"
        if ref_image is not None:
            payload["image"] = _tensor_to_data_uri(ref_image)
            endpoint = "/v1/images/edits"
        resp = _json_request(base + endpoint, method="POST", payload=payload)
        png_bytes = base64.b64decode(resp["data"][0]["b64_json"])
        return (_png_bytes_to_tensor(png_bytes),)


class TelaVideoRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "736x1024"}),
                "frames": ("INT", {"default": 73, "min": 5, "max": 1024}),
                "seed": ("INT", {"default": 0, "min": -1, "max": 0xFFFFFFFF}),
                "audio": (["generate", "forced", "none"], {"default": "generate"}),
            },
            "optional": {
                "model": ("STRING", {"default": ""}),
                "quant": ("STRING", {"default": ""}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "poll_interval_s": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 10.0, "step": 0.1}),
                "output_path": ("STRING", {"default": ""}),
                "ref_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "render"
    OUTPUT_NODE = True
    CATEGORY = "tela"

    def render(self, server_url, prompt, size, frames, seed, audio, model="", quant="",
               steps=0, cfg=0.0, poll_interval_s=0.5, output_path="", ref_image=None):
        base = server_url.rstrip("/")
        payload = {"prompt": prompt, "size": size, "frames": int(frames), "seed": int(seed), "audio": audio}
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if model.strip():
            payload["model"] = model.strip()
        if quant.strip():
            payload["quant"] = quant.strip()
        if ref_image is not None:
            payload["input_reference"] = _tensor_to_data_uri(ref_image)

        job = _json_request(base + "/v1/videos", method="POST", payload=payload)
        job_id = job["id"]
        while job.get("status") in ("queued", "in_progress"):
            time.sleep(float(poll_interval_s))
            job = _json_request(f"{base}/v1/videos/{job_id}", retry_budget_s=RETRY_BUDGET_S)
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
        _delete_video_job(base, job_id)
        return (out_file,)


NODE_CLASS_MAPPINGS = {
    "TelaImageRender": TelaImageRender,
    "TelaVideoRender": TelaVideoRender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaImageRender": "Tela Image Render",
    "TelaVideoRender": "Tela Video Render",
}
