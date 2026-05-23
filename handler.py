"""RunPod serverless handler for face detection, ArcFace embeddings,
age/gender estimation, alignment, annotation, and pairwise matching via
InsightFace.

Ethical-use note: this worker is intended for benign use cases such as photo
library organization, account verification with explicit consent, and
deduplication. It is NOT designed or licensed for surveillance, covert
identification of individuals, or any non-consensual matching.

Input keys (provide at least one image):
    image_url     : single image URL
    image_urls    : list of image URLs
    image_b64     : single image, raw base64 or data URI
    images        : list of {"type": "url"|"b64", "data": "..."}
    images_a / images_b : (optional) explicit A/B groups for cross-set matching

Top-level params:
    tasks         : subset of {"detect","attributes","embed","match","align","annotate"}
                    (default ["detect"])
    model_pack    : "buffalo_l" (default) | "buffalo_m" | "buffalo_s" | "antelopev2"
    det_size      : [w, h] (default [640, 640])
    det_thresh    : detection score threshold (default 0.5)
    max_faces     : per-image cap (default 50)
    match_threshold : cosine similarity threshold for "same_person" flag (default 0.4)
    providers     : list of ONNX runtime providers (auto-detected from env if omitted)
    device        : "auto" | "cuda" | "cpu" (selects provider list)
"""
from __future__ import annotations

import base64
import io
import os
import re
import traceback
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required.") from e

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as e:
    raise RuntimeError("Pillow is required.") from e

try:
    import cv2
except Exception as e:
    raise RuntimeError("opencv-python-headless is required.") from e

try:
    from insightface.app import FaceAnalysis
except Exception as e:
    FaceAnalysis = None




_VALID_TASKS = {"detect", "attributes", "embed", "match", "align", "annotate"}
_VALID_MODEL_PACKS = {"buffalo_l", "buffalo_m", "buffalo_s", "antelopev2"}

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)

_ARCFACE_REF_KPS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)




def _to_py_scalar(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    return _to_py_scalar(obj)




_APP_CACHE: Dict[Tuple[str, Tuple[str, ...], Tuple[int, int]], Any] = {}


def _resolve_providers(device: str, providers: Optional[List[str]]) -> List[str]:
    """Pick an ONNX runtime provider list given user hints + env."""
    if providers:
        return list(providers)
    dev = (device or "auto").lower()
    if dev == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if dev == "cpu":
        return ["CPUExecutionProvider"]
    if os.getenv("CUDA_VISIBLE_DEVICES") not in (None, "", "-1"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if os.path.exists("/usr/local/cuda") or os.getenv("NVIDIA_VISIBLE_DEVICES"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def get_app(
    model_pack: str,
    providers: List[str],
    det_size: Tuple[int, int],
    det_thresh: float = 0.5,
) -> Any:
    """Get or build a cached InsightFace FaceAnalysis app."""
    if FaceAnalysis is None:
        raise RuntimeError(
            "insightface is not installed. Add insightface>=0.7.3 to requirements."
        )
    key = (model_pack, tuple(providers), tuple(int(x) for x in det_size))
    app = _APP_CACHE.get(key)
    if app is not None:
        return app

    home = os.getenv("INSIGHTFACE_HOME", os.path.expanduser("~/.insightface"))
    app = FaceAnalysis(name=model_pack, root=home, providers=list(providers))
    ctx_id = 0 if any("CUDA" in p for p in providers) else -1
    app.prepare(
        ctx_id=ctx_id,
        det_size=(int(det_size[0]), int(det_size[1])),
        det_thresh=float(det_thresh),
    )
    _APP_CACHE[key] = app
    return app




def download_bytes(url: str, timeout: int = 60) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def decode_image_b64(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("image base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise ValueError(f"invalid base64 image data: {e}") from e


def collect_inputs(inp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize image_url / image_urls / image_b64 / images into a list."""
    items: List[Dict[str, Any]] = []

    single_url = inp.get("image_url")
    if isinstance(single_url, str) and single_url:
        items.append({"kind": "image_url", "url": single_url, "group": "main"})

    urls = inp.get("image_urls")
    if isinstance(urls, str):
        urls = [urls]
    for u in urls or []:
        if isinstance(u, str) and u:
            items.append({"kind": "image_url", "url": u, "group": "main"})

    single_b64 = inp.get("image_b64")
    if isinstance(single_b64, str) and single_b64:
        try:
            items.append(
                {"kind": "image_b64", "bytes": decode_image_b64(single_b64), "group": "main"}
            )
        except Exception as e:
            items.append({"kind": "image_b64", "error": str(e), "group": "main"})

    images = inp.get("images") or []
    if isinstance(images, dict):
        images = [images]
    for i, img in enumerate(images):
        if not isinstance(img, dict):
            items.append(
                {"kind": "image_b64", "error": f"images[{i}] is not an object", "group": "main"}
            )
            continue
        t = img.get("type")
        data = img.get("data")
        if t == "url":
            if not isinstance(data, str) or not data:
                items.append({"kind": "image_url", "error": f"images[{i}].data missing", "group": "main"})
            else:
                items.append({"kind": "image_url", "url": data, "group": "main"})
        elif t == "b64":
            try:
                items.append({"kind": "image_b64", "bytes": decode_image_b64(data), "group": "main"})
            except Exception as e:
                items.append({"kind": "image_b64", "error": str(e), "group": "main"})
        else:
            items.append(
                {"kind": "image_b64", "error": f"images[{i}].type must be 'url' or 'b64'", "group": "main"}
            )

    for group_name in ("images_a", "images_b"):
        group_list = inp.get(group_name) or []
        if isinstance(group_list, str):
            group_list = [group_list]
        for i, entry in enumerate(group_list):
            if isinstance(entry, str):
                items.append({"kind": "image_url", "url": entry, "group": group_name})
                continue
            if not isinstance(entry, dict):
                items.append({"kind": "image_b64", "error": f"{group_name}[{i}] invalid", "group": group_name})
                continue
            t = entry.get("type")
            data = entry.get("data")
            if t == "url":
                items.append({"kind": "image_url", "url": data, "group": group_name})
            elif t == "b64":
                try:
                    items.append({"kind": "image_b64", "bytes": decode_image_b64(data), "group": group_name})
                except Exception as e:
                    items.append({"kind": "image_b64", "error": str(e), "group": group_name})
            else:
                items.append(
                    {"kind": "image_b64", "error": f"{group_name}[{i}].type must be 'url' or 'b64'", "group": group_name}
                )

    return items




def image_bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    """Decode bytes into an OpenCV-style BGR uint8 ndarray."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = np.array(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_png_b64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute a 2x3 similarity transform mapping src -> dst (Umeyama)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    U, S, Vt = np.linalg.svd(A)
    d = np.ones(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    var_src = (src_demean ** 2).sum() / num
    scale = (S * d).sum() / (var_src + 1e-12)
    t = dst_mean - scale * R @ src_mean
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def align_face_112(bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Align a face to a 112x112 crop using 5-point landmarks."""
    kps = np.asarray(kps, dtype=np.float32)
    M = _umeyama_similarity(kps, _ARCFACE_REF_KPS)
    aligned = cv2.warpAffine(bgr, M.astype(np.float32), (112, 112), borderValue=0)
    return aligned




def normalize_vec(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n < eps:
        return v
    return v / n


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pairwise_similarity_matrix(embeddings: List[np.ndarray]) -> List[List[float]]:
    """Compute the full NxN cosine similarity matrix."""
    if not embeddings:
        return []
    M = np.stack([np.asarray(e, dtype=np.float32).ravel() for e in embeddings], axis=0)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1e-9
    Mn = M / norms
    sim = Mn @ Mn.T
    return sim.tolist()


def cross_similarity_matrix(
    a: List[np.ndarray], b: List[np.ndarray]
) -> List[List[float]]:
    """Compute the AxB cosine similarity matrix between two embedding sets."""
    if not a or not b:
        return []
    A = np.stack([np.asarray(e, dtype=np.float32).ravel() for e in a], axis=0)
    B = np.stack([np.asarray(e, dtype=np.float32).ravel() for e in b], axis=0)
    An = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-9, None)
    Bn = B / np.clip(np.linalg.norm(B, axis=1, keepdims=True), 1e-9, None)
    return (An @ Bn.T).tolist()


def matches_from_matrix(
    matrix: List[List[float]],
    threshold: float,
    skip_diagonal: bool = True,
    a_offset: int = 0,
    b_offset: int = 0,
) -> List[Dict[str, Any]]:
    """Flatten a similarity matrix into a list of (i, j, score, same_person)."""
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(matrix):
        for j, score in enumerate(row):
            if skip_diagonal and (i + a_offset) == (j + b_offset):
                continue
            if skip_diagonal and a_offset == b_offset and j <= i:
                continue
            out.append(
                {
                    "i": i + a_offset,
                    "j": j + b_offset,
                    "score": float(score),
                    "same_person": bool(score >= threshold),
                }
            )
    out.sort(key=lambda d: d["score"], reverse=True)
    return out




def _face_to_dict(
    face: Any,
    tasks: List[str],
    bgr: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Serialize an insightface Face object to a JSON-safe dict."""
    out: Dict[str, Any] = {}

    bbox = getattr(face, "bbox", None)
    if bbox is None and isinstance(face, dict):
        bbox = face.get("bbox")
    if bbox is not None:
        out["bbox"] = [float(x) for x in np.asarray(bbox).ravel().tolist()]

    score = getattr(face, "det_score", None)
    if score is None and isinstance(face, dict):
        score = face.get("det_score")
    if score is not None:
        out["det_score"] = float(score)

    kps = getattr(face, "kps", None)
    if kps is None and isinstance(face, dict):
        kps = face.get("kps")
    if kps is not None:
        out["kps"] = np.asarray(kps).tolist()

    if "attributes" in tasks:
        age = getattr(face, "age", None)
        if age is None and isinstance(face, dict):
            age = face.get("age")
        if age is not None:
            try:
                out["age"] = int(age)
            except Exception:
                out["age"] = float(age)
        gender = getattr(face, "gender", None)
        if gender is None and isinstance(face, dict):
            gender = face.get("gender")
        if gender is not None:
            if isinstance(gender, (int, np.integer)):
                out["gender"] = "M" if int(gender) == 1 else "F"
            else:
                out["gender"] = str(gender)

    if "embed" in tasks or "match" in tasks:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
        if emb is None and isinstance(face, dict):
            emb = face.get("embedding")
        if emb is not None:
            vec = normalize_vec(np.asarray(emb, dtype=np.float32))
            out["embedding"] = vec.tolist()

    if "align" in tasks and bgr is not None and kps is not None:
        try:
            aligned = align_face_112(bgr, np.asarray(kps, dtype=np.float32))
            out["aligned_b64"] = bgr_to_png_b64(aligned)
        except Exception as e:
            out["aligned_b64"] = ""
            out["align_error"] = str(e)

    return out


def _draw_annotation(
    bgr: np.ndarray,
    faces: List[Dict[str, Any]],
    show_labels: bool = True,
) -> np.ndarray:
    """Render bboxes + landmarks + (optional) age/gender/score labels."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for f in faces:
        bbox = f.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
        score = float(f.get("det_score", 0.0) or 0.0)
        color = (40, 200, 80) if score >= 0.85 else (240, 200, 40) if score >= 0.5 else (220, 60, 60)
        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)

        kps = f.get("kps") or []
        for pt in kps:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                px, py = int(round(pt[0])), int(round(pt[1]))
                draw.ellipse([(px - 2, py - 2), (px + 2, py + 2)], fill=color)

        if show_labels:
            parts: List[str] = [f"{score:.2f}"]
            if "age" in f:
                parts.append(f"{f['age']}y")
            if "gender" in f:
                parts.append(str(f["gender"]))
            label = " ".join(parts)
            ty = max(0, y1 - 12)
            if font is not None:
                draw.text((x1 + 2, ty), label, fill=color, font=font)
            else:
                draw.text((x1 + 2, ty), label, fill=color)

    out_rgb = np.array(pil)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def process_image(
    item: Dict[str, Any],
    opts: Dict[str, Any],
    tasks: List[str],
) -> Dict[str, Any]:
    """Run the selected tasks against a single image item."""
    kind = item["kind"]
    out: Dict[str, Any] = {"input": {"kind": kind, "group": item.get("group", "main")}}
    if kind == "image_url":
        out["input"]["url"] = item.get("url")

    if "error" in item:
        out["error"] = item["error"]
        out["faces"] = []
        return out

    try:
        if kind == "image_url":
            image_bytes = download_bytes(item["url"])
        else:
            image_bytes = item["bytes"]
    except Exception as e:
        out["error"] = f"fetch failed: {e}"
        out["faces"] = []
        return out

    try:
        bgr = image_bytes_to_bgr(image_bytes)
    except Exception as e:
        out["error"] = f"decode failed: {e}"
        out["faces"] = []
        return out

    out["size"] = [int(bgr.shape[1]), int(bgr.shape[0])]

    app = opts["__app__"]
    max_faces = int(opts.get("max_faces", 50) or 50)

    try:
        raw_faces = app.get(bgr) or []
    except Exception as e:
        out["error"] = f"face analysis failed: {e}"
        out["faces"] = []
        return out

    def _score(f: Any) -> float:
        s = getattr(f, "det_score", None)
        if s is None and isinstance(f, dict):
            s = f.get("det_score")
        try:
            return float(s)
        except Exception:
            return 0.0

    raw_faces = sorted(raw_faces, key=_score, reverse=True)[:max_faces]

    face_dicts: List[Dict[str, Any]] = []
    for f in raw_faces:
        face_dicts.append(_face_to_dict(f, tasks, bgr))
    out["faces"] = face_dicts

    if "annotate" in tasks:
        try:
            annotated = _draw_annotation(
                bgr, face_dicts, show_labels=bool(opts.get("annotate_labels", True))
            )
            out["annotated_b64"] = bgr_to_png_b64(annotated)
        except Exception as e:
            out["annotated_b64"] = ""
            out["annotate_error"] = str(e)

    return out




def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = event.get("input") or {}

    items = collect_inputs(inp)
    if not items:
        return {
            "error": "Missing input. Provide 'image_url', 'image_urls', 'image_b64', "
            "or 'images' (and optionally 'images_a' / 'images_b' for matching)."
        }

    tasks = inp.get("tasks") or ["detect"]
    if isinstance(tasks, str):
        tasks = [tasks]
    bad = [t for t in tasks if t not in _VALID_TASKS]
    if bad:
        return {
            "error": f"Unknown task(s): {bad}. Valid tasks: {sorted(_VALID_TASKS)}"
        }

    if "match" in tasks and "embed" not in tasks:
        tasks = list(tasks) + ["embed"]

    model_pack = str(inp.get("model_pack") or os.getenv("FACE_MODEL_PACK", "buffalo_l"))
    if model_pack not in _VALID_MODEL_PACKS:
        return {
            "error": f"Unknown model_pack '{model_pack}'. Valid: {sorted(_VALID_MODEL_PACKS)}"
        }

    det_size_raw = inp.get("det_size") or [640, 640]
    try:
        det_size = (int(det_size_raw[0]), int(det_size_raw[1]))
    except Exception:
        return {"error": "det_size must be a [w, h] list of two integers"}

    det_thresh = float(inp.get("det_thresh", 0.5))
    max_faces = int(inp.get("max_faces", 50))
    match_threshold = float(inp.get("match_threshold", 0.4))
    device = str(inp.get("device") or "auto").lower()
    providers = inp.get("providers")

    providers_resolved = _resolve_providers(device, providers)

    try:
        app = get_app(model_pack, providers_resolved, det_size, det_thresh)
    except Exception as e:
        return {
            "error": f"failed to initialize FaceAnalysis: {e}",
            "trace": traceback.format_exc(),
        }

    opts: Dict[str, Any] = {
        "model_pack": model_pack,
        "det_size": list(det_size),
        "det_thresh": det_thresh,
        "max_faces": max_faces,
        "match_threshold": match_threshold,
        "providers": providers_resolved,
        "device": device,
        "annotate_labels": bool(inp.get("annotate_labels", True)),
        "__app__": app,
    }

    results: List[Dict[str, Any]] = []
    for item in items:
        results.append(process_image(item, opts, tasks))

    response: Dict[str, Any] = {
        "results": results,
        "tasks": tasks,
        "model_pack": model_pack,
        "det_size": list(det_size),
        "det_thresh": det_thresh,
        "max_faces": max_faces,
        "providers": providers_resolved,
        "device": device,
    }

    if "match" in tasks:
        response["match_threshold"] = match_threshold
        groups_present = sorted({it.get("group", "main") for it in items})
        has_explicit_groups = ("images_a" in groups_present) and ("images_b" in groups_present)

        flat: List[Dict[str, Any]] = []
        for img_idx, r in enumerate(results):
            group = r.get("input", {}).get("group", "main")
            for face_idx, f in enumerate(r.get("faces", [])):
                emb = f.get("embedding")
                if emb is None:
                    continue
                flat.append(
                    {
                        "image_index": img_idx,
                        "face_index": face_idx,
                        "group": group,
                        "embedding": np.asarray(emb, dtype=np.float32),
                    }
                )

        face_refs = [
            {"image_index": e["image_index"], "face_index": e["face_index"], "group": e["group"]}
            for e in flat
        ]

        if has_explicit_groups:
            a_entries = [e for e in flat if e["group"] == "images_a"]
            b_entries = [e for e in flat if e["group"] == "images_b"]
            a_refs = [
                {"image_index": e["image_index"], "face_index": e["face_index"]}
                for e in a_entries
            ]
            b_refs = [
                {"image_index": e["image_index"], "face_index": e["face_index"]}
                for e in b_entries
            ]
            sim = cross_similarity_matrix(
                [e["embedding"] for e in a_entries],
                [e["embedding"] for e in b_entries],
            )
            response["match_mode"] = "cross_groups"
            response["face_refs_a"] = a_refs
            response["face_refs_b"] = b_refs
            response["similarity_matrix"] = sim
            response["matches"] = [
                {
                    "i": m["i"],
                    "j": m["j"],
                    "a": a_refs[m["i"]] if m["i"] < len(a_refs) else None,
                    "b": b_refs[m["j"]] if m["j"] < len(b_refs) else None,
                    "score": m["score"],
                    "same_person": m["same_person"],
                }
                for m in matches_from_matrix(
                    sim, match_threshold, skip_diagonal=False
                )
            ]
        else:
            sim = pairwise_similarity_matrix([e["embedding"] for e in flat])
            response["match_mode"] = "all_pairs"
            response["face_refs"] = face_refs
            response["similarity_matrix"] = sim
            pairs: List[Dict[str, Any]] = []
            for i in range(len(sim)):
                for j in range(i + 1, len(sim[i])):
                    score = float(sim[i][j])
                    pairs.append(
                        {
                            "i": i,
                            "j": j,
                            "a": face_refs[i],
                            "b": face_refs[j],
                            "score": score,
                            "same_person": bool(score >= match_threshold),
                        }
                    )
            pairs.sort(key=lambda d: d["score"], reverse=True)
            response["matches"] = pairs

    return json_safe(response)


if __name__ == "__main__" and runpod is not None:
    runpod.serverless.start({"handler": handler})
