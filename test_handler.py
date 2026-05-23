"""CPU-runnable tests for handler.py.

InsightFace is mocked via ``sys.modules`` injection so weight downloads,
ONNX runtime, and GPU code paths never run. A deterministic "fake" face
detector returns one or two faces per image whose embeddings are derived
from a hash of the image bytes — same image bytes yield (nearly) identical
embeddings, so the matching code path can be validated end-to-end.

Run with:
    python3 test_handler.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import sys
import threading
import traceback
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")




import numpy as np
from PIL import Image, ImageDraw


class _FakeFace:
    """Stand-in for the insightface Face object."""

    def __init__(
        self,
        bbox: List[float],
        det_score: float,
        kps: List[List[float]],
        normed_embedding: np.ndarray,
        age: int,
        gender: int,
    ) -> None:
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = float(det_score)
        self.kps = np.asarray(kps, dtype=np.float32)
        self.normed_embedding = np.asarray(normed_embedding, dtype=np.float32)
        self.embedding = self.normed_embedding * 10.0
        self.age = int(age)
        self.gender = int(gender)


def _bytes_to_embedding(image_bgr: np.ndarray) -> np.ndarray:
    """Deterministic 512-dim normalized embedding from image pixels."""
    h = hashlib.sha256(image_bgr.tobytes()).digest()
    pool = (h * ((512 * 8 // len(h)) + 1))[: 512 * 8]
    arr = np.frombuffer(pool, dtype=np.uint8).astype(np.float32)
    arr = arr.reshape(512, 8).mean(axis=1)
    arr = arr - arr.mean()
    n = np.linalg.norm(arr) or 1.0
    return (arr / n).astype(np.float32)


class _FakeFaceAnalysis:
    """Cache-friendly fake that imitates the FaceAnalysis interface."""

    instances: List["_FakeFaceAnalysis"] = []

    def __init__(self, name: str = "buffalo_l", root: str = "", providers=None, **_) -> None:
        self.name = name
        self.root = root
        self.providers = list(providers or [])
        self.ctx_id = -1
        self.det_size = (640, 640)
        self.det_thresh = 0.5
        _FakeFaceAnalysis.instances.append(self)

    def prepare(self, ctx_id: int = -1, det_size=(640, 640), det_thresh: float = 0.5) -> None:
        self.ctx_id = int(ctx_id)
        self.det_size = tuple(int(x) for x in det_size)
        self.det_thresh = float(det_thresh)

    def get(self, bgr: np.ndarray) -> List[_FakeFace]:
        """Return 0–2 fake faces depending on a marker in the image bytes."""
        h, w = bgr.shape[:2]
        first = int(bgr.flat[0]) if bgr.size else 0
        if first == 17 and bool((bgr == 17).all()):
            return []

        count = 2 if (first % 2 == 0 and w >= 200) else 1
        emb = _bytes_to_embedding(bgr)
        out: List[_FakeFace] = []
        for k in range(count):
            shift = k * 10
            bbox = [50 + shift, 60 + shift, 50 + shift + 80, 60 + shift + 100]
            kps = [
                [70 + shift, 90 + shift],
                [110 + shift, 90 + shift],
                [90 + shift, 110 + shift],
                [75 + shift, 130 + shift],
                [105 + shift, 130 + shift],
            ]
            if k == 0:
                vec = emb
            else:
                vec = emb.copy()
                vec[0] = -vec[0]
                vec = vec / (np.linalg.norm(vec) or 1.0)
            out.append(
                _FakeFace(
                    bbox=bbox,
                    det_score=0.92 - 0.1 * k,
                    kps=kps,
                    normed_embedding=vec,
                    age=30 + 5 * k,
                    gender=1 - k,
                )
            )
        return out


fake_insightface = types.ModuleType("insightface")
fake_insightface_app = types.ModuleType("insightface.app")
fake_insightface_app.FaceAnalysis = _FakeFaceAnalysis
fake_insightface.app = fake_insightface_app
sys.modules["insightface"] = fake_insightface
sys.modules["insightface.app"] = fake_insightface_app

import handler as H




_FAILURES: List[str] = []


def _check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        msg = f"  FAIL  {name}: {detail}" if detail else f"  FAIL  {name}"
        print(msg)
        _FAILURES.append(name)


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_face_like_image(seed: int = 1, size: Tuple[int, int] = (320, 320)) -> bytes:
    """A simple multi-color image so hashes are stable & differ across seeds."""
    img = Image.new("RGB", size, (seed % 200 + 30, (seed * 7) % 220, (seed * 13) % 230))
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 60, 240, 240), fill=(220, 200, 180))
    draw.text((90, 150), f"S{seed}", fill="black")
    return _png_bytes(img)


def _make_blank_no_face_image() -> bytes:
    """An image our fake recognizes as 'no faces': solid color 17."""
    arr = np.full((100, 100, 3), 17, dtype=np.uint8)
    img = Image.fromarray(arr)
    return _png_bytes(img)


class _BlobHandler(BaseHTTPRequestHandler):
    routes: Dict[str, Tuple[bytes, str]] = {}

    def do_GET(self):
        item = self.routes.get(self.path)
        if item is None:
            self.send_response(404)
            self.end_headers()
            return
        body, ctype = item
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args, **kwargs):
        return


def _start_blob_server(blobs: Dict[str, Tuple[bytes, str]]):
    _BlobHandler.routes = blobs
    httpd = HTTPServer(("127.0.0.1", 0), _BlobHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port




def test_cosine_similarity():
    _section("cosine_similarity helper")
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    d = np.array([-1.0, 0.0, 0.0])
    _check("identical vectors -> 1.0", abs(H.cosine_similarity(a, b) - 1.0) < 1e-6)
    _check("orthogonal vectors -> 0.0", abs(H.cosine_similarity(a, c)) < 1e-6)
    _check("anti-parallel vectors -> -1.0", abs(H.cosine_similarity(a, d) + 1.0) < 1e-6)
    _check("zero vector safe", H.cosine_similarity(np.zeros(3), b) == 0.0)


def test_normalize_vec():
    _section("normalize_vec")
    v = np.array([3.0, 4.0])
    n = H.normalize_vec(v)
    _check("magnitude == 1.0", abs(float(np.linalg.norm(n)) - 1.0) < 1e-6)
    _check("zero stays zero", float(np.linalg.norm(H.normalize_vec(np.zeros(4)))) == 0.0)


def test_pairwise_matrix():
    _section("pairwise_similarity_matrix")
    a = np.array([1.0, 0.0])
    b = np.array([1.0, 0.0])
    c = np.array([0.0, 1.0])
    M = H.pairwise_similarity_matrix([a, b, c])
    _check("matrix is 3x3", len(M) == 3 and all(len(r) == 3 for r in M))
    _check("diagonal == 1.0",
           abs(M[0][0] - 1.0) < 1e-6 and abs(M[1][1] - 1.0) < 1e-6 and abs(M[2][2] - 1.0) < 1e-6)
    _check("symmetric", abs(M[0][2] - M[2][0]) < 1e-6)
    _check("a vs b == 1.0", abs(M[0][1] - 1.0) < 1e-6)
    _check("a vs c == 0.0", abs(M[0][2]) < 1e-6)


def test_cross_matrix():
    _section("cross_similarity_matrix")
    a = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    b = [np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([0.0, 1.0])]
    M = H.cross_similarity_matrix(a, b)
    _check("shape is 2x3", len(M) == 2 and all(len(r) == 3 for r in M))
    _check("a[0] vs b[0] == 1.0", abs(M[0][0] - 1.0) < 1e-6)
    _check("a[0] vs b[1] == -1.0", abs(M[0][1] + 1.0) < 1e-6)
    _check("a[1] vs b[2] == 1.0", abs(M[1][2] - 1.0) < 1e-6)


def test_match_threshold_logic():
    _section("matches_from_matrix threshold logic")
    M = [[1.0, 0.9, 0.3], [0.9, 1.0, 0.2], [0.3, 0.2, 1.0]]
    pairs = H.matches_from_matrix(M, threshold=0.5, skip_diagonal=True)
    _check("pairwise unique count == 3", len(pairs) == 3, f"got {len(pairs)}")
    same = [p for p in pairs if p["same_person"]]
    _check("one same_person above 0.5", len(same) == 1 and same[0]["score"] == 0.9)
    cross = H.matches_from_matrix(M, threshold=0.5, skip_diagonal=False)
    _check("cross count == 9", len(cross) == 9, f"got {len(cross)}")


def test_decode_image_b64():
    _section("decode_image_b64")
    raw = base64.b64encode(b"hi").decode("ascii")
    _check("raw b64 decodes", H.decode_image_b64(raw) == b"hi")
    duri = "data:image/png;base64," + raw
    _check("data URI decodes", H.decode_image_b64(duri) == b"hi")
    raised = False
    try:
        H.decode_image_b64("")
    except ValueError:
        raised = True
    _check("empty raises", raised)


def test_collect_inputs():
    _section("collect_inputs resolves all input forms")
    raw_png = _make_face_like_image(1)
    b64 = base64.b64encode(raw_png).decode("ascii")
    items = H.collect_inputs(
        {
            "image_url": "https://example.com/x.png",
            "image_urls": ["https://example.com/a.png", "https://example.com/b.png"],
            "image_b64": b64,
            "images": [
                {"type": "url", "data": "https://example.com/c.png"},
                {"type": "b64", "data": b64},
                {"type": "wat", "data": "x"},
            ],
            "images_a": ["https://example.com/A.png"],
            "images_b": [{"type": "b64", "data": b64}],
        }
    )
    kinds = [(it["kind"], it["group"]) for it in items]
    _check("counted 9 items", len(items) == 9, f"got {len(items)} -> {kinds}")
    _check("image_url first", items[0]["kind"] == "image_url" and items[0]["group"] == "main")
    _check("images_a tagged", any(it["group"] == "images_a" for it in items))
    _check("images_b tagged", any(it["group"] == "images_b" for it in items))
    _check("unknown type recorded as error", any("error" in it for it in items))


def test_handler_missing_input():
    _section("handler — missing input")
    out = H.handler({"input": {}})
    _check("error returned", "error" in out, str(out))


def test_handler_unknown_task():
    _section("handler — unknown task")
    out = H.handler(
        {"input": {"image_b64": base64.b64encode(_make_face_like_image(2)).decode("ascii"),
                   "tasks": ["bogus"]}}
    )
    _check("error returned", "error" in out, str(out))


def test_handler_unknown_model():
    _section("handler — unknown model_pack")
    out = H.handler(
        {"input": {"image_b64": base64.b64encode(_make_face_like_image(2)).decode("ascii"),
                   "model_pack": "not_a_pack"}}
    )
    _check("error returned", "error" in out, str(out))


def test_detect_single_image_b64():
    _section("detect on a single b64 image")
    b64 = base64.b64encode(_make_face_like_image(3)).decode("ascii")
    out = H.handler({"input": {"image_b64": b64, "tasks": ["detect"], "device": "cpu"}})
    _check("results length 1", len(out["results"]) == 1, str(out)[:300])
    r = out["results"][0]
    _check("no error on result", "error" not in r, r.get("error", ""))
    faces = r.get("faces", [])
    _check(">=1 face detected", len(faces) >= 1, f"faces={len(faces)}")
    f0 = faces[0]
    _check("face has bbox length 4", isinstance(f0.get("bbox"), list) and len(f0["bbox"]) == 4)
    _check("face has det_score float", isinstance(f0.get("det_score"), float))
    _check("face has 5 kps", isinstance(f0.get("kps"), list) and len(f0["kps"]) == 5)
    _check("no embedding when not requested", "embedding" not in f0)


def test_detect_no_faces():
    _section("detect on a blank image (no faces)")
    b64 = base64.b64encode(_make_blank_no_face_image()).decode("ascii")
    out = H.handler({"input": {"image_b64": b64, "tasks": ["detect"], "device": "cpu"}})
    r = out["results"][0]
    _check("no error on result", "error" not in r, r.get("error", ""))
    _check("zero faces", len(r.get("faces", [])) == 0)


def test_attributes_task():
    _section("attributes task adds age/gender")
    b64 = base64.b64encode(_make_face_like_image(4)).decode("ascii")
    out = H.handler(
        {"input": {"image_b64": b64, "tasks": ["detect", "attributes"], "device": "cpu"}}
    )
    f0 = out["results"][0]["faces"][0]
    _check("age present", "age" in f0)
    _check("gender in {'M','F'}", f0.get("gender") in ("M", "F"), str(f0.get("gender")))


def test_embed_task():
    _section("embed task adds 512-dim normalized embedding")
    b64 = base64.b64encode(_make_face_like_image(5)).decode("ascii")
    out = H.handler({"input": {"image_b64": b64, "tasks": ["detect", "embed"], "device": "cpu"}})
    f0 = out["results"][0]["faces"][0]
    emb = f0.get("embedding")
    _check("embedding is a list", isinstance(emb, list))
    _check("embedding has 512 dims", len(emb) == 512, f"got {len(emb) if isinstance(emb, list) else 'n/a'}")
    mag = float(np.linalg.norm(np.asarray(emb, dtype=np.float32)))
    _check("embedding is unit norm", abs(mag - 1.0) < 1e-4, f"|emb|={mag}")


def test_align_task():
    _section("align task produces aligned crops")
    b64 = base64.b64encode(_make_face_like_image(6)).decode("ascii")
    out = H.handler({"input": {"image_b64": b64, "tasks": ["detect", "align"], "device": "cpu"}})
    f0 = out["results"][0]["faces"][0]
    aligned_b64 = f0.get("aligned_b64")
    _check("aligned_b64 present", isinstance(aligned_b64, str) and len(aligned_b64) > 0)
    if aligned_b64:
        try:
            img = Image.open(io.BytesIO(base64.b64decode(aligned_b64)))
            _check("aligned is 112x112", img.size == (112, 112), str(img.size))
        except Exception as e:
            _check("aligned decodes as image", False, str(e))


def test_annotate_task():
    _section("annotate task draws on the image")
    b64 = base64.b64encode(_make_face_like_image(7)).decode("ascii")
    out = H.handler(
        {"input": {"image_b64": b64, "tasks": ["detect", "attributes", "annotate"], "device": "cpu"}}
    )
    annotated_b64 = out["results"][0].get("annotated_b64")
    _check("annotated_b64 present", isinstance(annotated_b64, str) and len(annotated_b64) > 0)
    if annotated_b64:
        try:
            img = Image.open(io.BytesIO(base64.b64decode(annotated_b64)))
            _check("annotated is a PNG", img.size[0] > 0 and img.size[1] > 0)
        except Exception as e:
            _check("annotated decodes", False, str(e))


def test_match_pairwise_end_to_end():
    _section("end-to-end: detect + embed + match across 3 images")
    same_img = _make_face_like_image(8)
    diff_img = _make_face_like_image(99)
    out = H.handler(
        {
            "input": {
                "images": [
                    {"type": "b64", "data": base64.b64encode(same_img).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(same_img).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(diff_img).decode("ascii")},
                ],
                "tasks": ["detect", "embed", "match"],
                "match_threshold": 0.4,
                "device": "cpu",
            }
        }
    )
    _check("match_mode is all_pairs", out.get("match_mode") == "all_pairs", str(out.get("match_mode")))
    sim = out.get("similarity_matrix")
    _check("similarity_matrix is square", isinstance(sim, list) and len(sim) > 1 and len(sim[0]) == len(sim))
    refs = out["face_refs"]
    img0_face0 = next(i for i, r in enumerate(refs) if r["image_index"] == 0 and r["face_index"] == 0)
    img1_face0 = next(i for i, r in enumerate(refs) if r["image_index"] == 1 and r["face_index"] == 0)
    img2_face0 = next(i for i, r in enumerate(refs) if r["image_index"] == 2 and r["face_index"] == 0)
    s_same = sim[img0_face0][img1_face0]
    s_diff = sim[img0_face0][img2_face0]
    _check("same-image embeddings are ~identical", abs(s_same - 1.0) < 1e-4, f"got {s_same}")
    _check("different-image embeddings are not identical", s_diff < 0.99, f"got {s_diff}")
    matches = out.get("matches", [])
    _check("matches list non-empty", len(matches) > 0)
    _check(
        "top match is between identical images",
        matches[0]["same_person"] is True and matches[0]["score"] >= 0.4,
        str(matches[0]),
    )
    has_self_pair = any(
        m["a"]["image_index"] == 0 and m["b"]["image_index"] == 1 for m in matches
    )
    _check("matches include the (img0, img1) pair", has_self_pair)


def test_match_cross_groups():
    _section("cross-group matching with images_a / images_b")
    a_img = _make_face_like_image(10)
    b_img_same = _make_face_like_image(10)
    b_img_diff = _make_face_like_image(200)
    out = H.handler(
        {
            "input": {
                "images_a": [{"type": "b64", "data": base64.b64encode(a_img).decode("ascii")}],
                "images_b": [
                    {"type": "b64", "data": base64.b64encode(b_img_same).decode("ascii")},
                    {"type": "b64", "data": base64.b64encode(b_img_diff).decode("ascii")},
                ],
                "tasks": ["embed", "match"],
                "match_threshold": 0.4,
                "device": "cpu",
            }
        }
    )
    _check("match_mode is cross_groups", out.get("match_mode") == "cross_groups",
           str(out.get("match_mode")))
    sim = out.get("similarity_matrix")
    _check("matrix is 1 x N", isinstance(sim, list) and len(sim) >= 1 and len(sim[0]) >= 2,
           str(sim))
    matches = out.get("matches", [])
    _check("at least one match returned", len(matches) > 0)
    top = matches[0]
    _check("top cross-match is same_person", top["same_person"] is True, str(top))


def test_match_implies_embed():
    _section("requesting match without embed auto-adds embed")
    b64 = base64.b64encode(_make_face_like_image(11)).decode("ascii")
    out = H.handler(
        {"input": {"image_b64": b64, "tasks": ["detect", "match"], "device": "cpu"}}
    )
    _check("embed was added to tasks", "embed" in out.get("tasks", []), str(out.get("tasks")))
    _check("face has embedding", "embedding" in out["results"][0]["faces"][0])


def test_url_input_via_local_server():
    _section("image_url input via localhost blob server")
    png = _make_face_like_image(12)
    httpd, port = _start_blob_server({"/f.png": (png, "image/png")})
    try:
        out = H.handler(
            {"input": {"image_url": f"http://127.0.0.1:{port}/f.png",
                        "tasks": ["detect"], "device": "cpu"}}
        )
    finally:
        httpd.shutdown()
    r = out["results"][0]
    _check("URL fetch succeeded", "error" not in r, r.get("error", ""))
    _check("input echoed as image_url",
           r.get("input", {}).get("kind") == "image_url" and "url" in r["input"])
    _check(">=1 face from URL image", len(r.get("faces", [])) >= 1)


def test_max_faces_cap():
    _section("max_faces caps face count")
    b64 = base64.b64encode(_make_face_like_image(14)).decode("ascii")
    out = H.handler(
        {"input": {"image_b64": b64, "tasks": ["detect"], "max_faces": 1, "device": "cpu"}}
    )
    faces = out["results"][0]["faces"]
    _check("<=1 face returned", len(faces) <= 1, f"got {len(faces)}")


def test_resolve_providers():
    _section("_resolve_providers selects expected backend")
    _check("device=cpu -> CPU only",
           H._resolve_providers("cpu", None) == ["CPUExecutionProvider"])
    cuda_list = H._resolve_providers("cuda", None)
    _check("device=cuda -> CUDA first",
           cuda_list[0] == "CUDAExecutionProvider" and "CPUExecutionProvider" in cuda_list)
    _check("explicit override honored",
           H._resolve_providers("auto", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"])




def main():
    suites = [
        test_cosine_similarity,
        test_normalize_vec,
        test_pairwise_matrix,
        test_cross_matrix,
        test_match_threshold_logic,
        test_decode_image_b64,
        test_collect_inputs,
        test_handler_missing_input,
        test_handler_unknown_task,
        test_handler_unknown_model,
        test_detect_single_image_b64,
        test_detect_no_faces,
        test_attributes_task,
        test_embed_task,
        test_align_task,
        test_annotate_task,
        test_match_pairwise_end_to_end,
        test_match_cross_groups,
        test_match_implies_embed,
        test_url_input_via_local_server,
        test_max_faces_cap,
        test_resolve_providers,
    ]
    for fn in suites:
        try:
            fn()
        except Exception:
            print(f"  FAIL  {fn.__name__} raised:")
            traceback.print_exc()
            _FAILURES.append(fn.__name__)

    print(f"\n--- {len(_FAILURES)} failure(s) ---")
    if _FAILURES:
        for f in _FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
