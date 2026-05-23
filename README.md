# Runpod Face (Detect · Embed · Match · Attributes)

Serverless GPU/CPU face analysis worker for Runpod powered by [InsightFace](https://github.com/deepinsight/insightface) and ONNX Runtime.

It returns, per detected face:
- bounding box (`bbox`) and detection score (`det_score`),
- 5-point facial landmarks (`kps`),
- optional 512-dim ArcFace embedding,
- optional age and gender estimate,
- optional aligned 112x112 crop,
- and, across a batch of images, a cosine-similarity matrix plus a pairwise "same person?" list.

---

## Intended use & ethics (please read)

This worker is built for **benign, consent-based** use cases:

- Organizing personal photo libraries (faces clustering, dedup).
- Verifying account ownership where the user has **explicitly consented** to provide a selfie.
- Removing near-duplicate faces from a private gallery.
- Educational / research demos with public sample images.

It is **not designed, licensed, or supported** for:

- Surveillance, identification of bystanders, or any non-consensual recognition.
- Building databases that link individuals to identities without their permission.
- Law-enforcement tooling, employment screening, or any high-stakes decisioning.
- Inferences about emotion, "trustworthiness", or other pseudoscientific categories.

If you are unsure whether your use case is appropriate, default to **not deploying** this worker. ArcFace embeddings are powerful — treat them as PII and store/transmit them accordingly.

---

## Features

- **Multi-task** in one call: `detect`, `attributes`, `embed`, `match`, `align`, `annotate`.
- **Multi-image batching** with per-image error isolation (one bad URL doesn't fail the whole call).
- **Cross-set matching** via optional `images_a` / `images_b` for "find this person in this gallery" flows.
- **Model packs**: `buffalo_l` (default, balanced), `buffalo_m`, `buffalo_s` (fast), `antelopev2` (best accuracy).
- **GPU + CPU**: auto-detects CUDA, can be forced via `device: "cpu"`.
- **Standard ArcFace alignment** to 112x112 using 5-point landmarks (Umeyama similarity transform).
- **JSON-safe output**: all `numpy` types are converted; image artifacts are base64 PNG.

---

## Input schema

Provide at least one image via any of these top-level keys:

| Key            | Type                              | Notes |
| -------------- | --------------------------------- | ----- |
| `image_url`    | string                            | Single image URL. |
| `image_urls`   | string[]                          | Multiple URLs. |
| `image_b64`    | string                            | Raw base64 or `data:image/png;base64,...` data URI. |
| `images`       | `{type: "url"|"b64", data: ...}[]` | Mixed-form list. |
| `images_a`     | (string | object)[]               | Optional A-group for `images_a × images_b` matching. |
| `images_b`     | (string | object)[]               | Optional B-group; pairs with `images_a`. |

### Task list

`tasks` is an array; default is `["detect"]`. Allowed values:

| Task         | What it adds |
| ------------ | ------------ |
| `detect`     | `bbox`, `det_score`, `kps` per face. |
| `attributes` | `age` (int) and `gender` (`"M"` / `"F"`) per face. |
| `embed`      | `embedding` (512-dim, L2-normalized) per face. |
| `match`      | Implies `embed`. Computes the similarity matrix + sorted match list. |
| `align`      | `aligned_b64` per face — a 112x112 ArcFace-aligned PNG. |
| `annotate`   | `annotated_b64` per image — the input with boxes + landmarks + labels. |

### Other parameters

| Param              | Default        | Description |
| ------------------ | -------------- | ----------- |
| `model_pack`       | `"buffalo_l"`  | One of `buffalo_l`, `buffalo_m`, `buffalo_s`, `antelopev2`. Also reads `FACE_MODEL_PACK` env. |
| `det_size`         | `[640, 640]`   | Detector input resolution. |
| `det_thresh`       | `0.5`          | Minimum detection score. |
| `max_faces`        | `50`           | Per-image cap (sorted by score, descending). |
| `match_threshold`  | `0.4`          | Cosine threshold for the boolean `same_person` flag. |
| `device`           | `"auto"`       | `"auto"` / `"cuda"` / `"cpu"`. |
| `providers`        | (auto)         | Explicit ONNX runtime providers (e.g. `["CUDAExecutionProvider"]`). |
| `annotate_labels`  | `true`         | Toggle text labels on the annotated image. |

---

## Output schema

```jsonc
{
  "results": [
    {
      "input": { "kind": "image_url", "url": "...", "group": "main" },
      "size":  [w, h],
      "faces": [
        {
          "bbox": [x1, y1, x2, y2],
          "det_score": 0.97,
          "kps": [[x,y], [x,y], [x,y], [x,y], [x,y]],
          "age": 31,                  // attributes
          "gender": "M",              // attributes
          "embedding": [/* 512 floats, |v|=1 */], // embed/match
          "aligned_b64": "iVBORw0..." // align (112x112 PNG)
        }
      ],
      "annotated_b64": "iVBORw0..." // annotate
    }
  ],
  "tasks": ["detect", "embed", "match"],
  "model_pack": "buffalo_l",
  "det_size": [640, 640],
  "det_thresh": 0.5,
  "max_faces": 50,
  "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
  "device": "auto",

  // match-only fields:
  "match_threshold": 0.4,
  "match_mode": "all_pairs" | "cross_groups",
  "face_refs": [ {"image_index": 0, "face_index": 0, "group": "main"}, ... ],
  "similarity_matrix": [[1.0, 0.92, 0.11], ...],
  "matches": [
    { "i": 0, "j": 1,
      "a": {"image_index": 0, "face_index": 0},
      "b": {"image_index": 1, "face_index": 0},
      "score": 0.92, "same_person": true }
  ]
}
```

In `cross_groups` mode, `face_refs` is split into `face_refs_a` / `face_refs_b` and the matrix has shape `len(A) × len(B)`.

---

## Examples

### 1. Detect faces in a single image

```json
{
  "input": {
    "image_url": "https://ultralytics.com/images/zidane.jpg",
    "tasks": ["detect"]
  }
}
```

### 2. Age & gender

```json
{
  "input": {
    "image_url": "https://example.com/photo.jpg",
    "tasks": ["detect", "attributes"]
  }
}
```

### 3. Extract 512-dim embeddings

```json
{
  "input": {
    "image_urls": [
      "https://example.com/selfie.jpg",
      "https://example.com/avatar.jpg"
    ],
    "tasks": ["detect", "embed"],
    "model_pack": "buffalo_l"
  }
}
```

### 4. All-pairs matching (cluster a small gallery)

```json
{
  "input": {
    "image_urls": [
      "https://example.com/a1.jpg",
      "https://example.com/a2.jpg",
      "https://example.com/b1.jpg"
    ],
    "tasks": ["detect", "embed", "match"],
    "match_threshold": 0.4
  }
}
```

The response includes `similarity_matrix` (N×N), and `matches` sorted by score descending.

### 5. "Is this the same person?" (cross-group)

Use `images_a` for the reference identity (e.g. a stored selfie) and `images_b` for the candidate(s). The handler computes a `|A| × |B|` matrix and never compares within-group.

```json
{
  "input": {
    "images_a": ["https://example.com/reference.jpg"],
    "images_b": [
      "https://example.com/candidate-1.jpg",
      "https://example.com/candidate-2.jpg"
    ],
    "tasks": ["embed", "match"],
    "match_threshold": 0.4
  }
}
```

### 6. Aligned 112x112 crops

```json
{
  "input": {
    "image_url": "https://example.com/photo.jpg",
    "tasks": ["detect", "align"]
  }
}
```

`aligned_b64` per face is a 112x112 PNG suitable for feeding to a downstream recognizer.

### 7. Annotated image with labels

```json
{
  "input": {
    "image_url": "https://example.com/photo.jpg",
    "tasks": ["detect", "attributes", "annotate"],
    "annotate_labels": true
  }
}
```

Returns `annotated_b64` — the input image with green/yellow/red boxes (by confidence), red landmark dots, and `<score> <age>y <gender>` labels.

### 8. High-precision detection

Tighten the detector threshold for screenshots / id photos:

```json
{
  "input": {
    "image_url": "https://example.com/id_photo.jpg",
    "tasks": ["detect"],
    "det_thresh": 0.7,
    "model_pack": "antelopev2"
  }
}
```

---

## Model pack comparison

| Pack          | Detector       | Recognizer        | Attributes | Approx. size | When to use                          |
| ------------- | -------------- | ----------------- | ---------- | ------------ | ------------------------------------ |
| `buffalo_s`   | SCRFD-500MF    | MobileFaceNet     | yes        | ~16 MB       | Latency-sensitive, mobile-class CPUs |
| `buffalo_m`   | SCRFD-2.5G     | ResNet50-derived  | yes        | ~120 MB      | Balanced quality + cost              |
| `buffalo_l`   | SCRFD-10G      | ResNet50 ArcFace  | yes        | ~280 MB      | Default — robust recognition         |
| `antelopev2`  | SCRFD-10G      | ResNet100 R2N     | yes        | ~360 MB      | Best accuracy; slower                |

> Sizes are approximate and reflect the bundled ONNX archives. Models are downloaded to `INSIGHTFACE_HOME` on first use (default `/root/.insightface`) and persist for subsequent invocations.

---

## Deployment

### On Runpod

The `.runpod/` directory contains `hub.json` (project metadata + presets) and `tests.json` (smoke tests). Push this repo to GitHub, then add it via the Runpod Hub UI to create a serverless template.

Presets shipped: **Fast (buffalo_s)**, **Balanced (buffalo_l)**, **Best (antelopev2)**, **Match Mode**.

Set environment variables in Runpod:

| Variable          | Purpose                                                          |
| ----------------- | ---------------------------------------------------------------- |
| `FACE_MODEL_PACK` | Default model pack if the request omits `model_pack`.            |
| `INSIGHTFACE_HOME`| Where the worker caches ONNX model files (default `/root/.insightface`). |

### Building the Docker image yourself

```bash
docker build -t runpod-face .
docker run --rm --gpus all -e FACE_MODEL_PACK=buffalo_l runpod-face
```

The `Dockerfile` pre-downloads the default model pack at build time using `onnxruntime`'s CPU provider; this trades a larger image for faster cold starts. If the prefetch fails (e.g. no network during build), the worker simply downloads the pack on the first request instead.

---

## Local testing

The unit tests mock `insightface.app.FaceAnalysis` with a deterministic fake, so they run end-to-end on CPU without downloading any weights or ONNX models.

```bash
python3 test_handler.py
```

Expected last line: `ALL TESTS PASSED`.

The test suite exercises:

- The cosine-similarity / pairwise / cross-similarity helpers.
- Match-threshold logic (`same_person` flag, pairwise dedupe).
- Input collection across `image_url`, `image_urls`, `image_b64`, `images`, and `images_a/b`.
- The end-to-end `detect → embed → match` pipeline on synthetic images (same-bytes images produce identical embeddings — exercising the "same person" path).
- `align` (verifies 112x112 output), `annotate` (verifies decodable PNG), and `attributes` (age/gender wiring).
- Cross-group matching, `max_faces` cap, `_resolve_providers`, and error paths (missing input, unknown task, unknown model pack).

---

## Notes on ONNX runtime providers

The worker installs `onnxruntime-gpu`, which contains both `CUDAExecutionProvider` and `CPUExecutionProvider`. Selection rules:

- `device: "cuda"` -> `["CUDAExecutionProvider", "CPUExecutionProvider"]` (CUDA, fall back to CPU).
- `device: "cpu"`  -> `["CPUExecutionProvider"]`.
- `device: "auto"` (default) -> CUDA when `CUDA_VISIBLE_DEVICES` or `/usr/local/cuda` is present, otherwise CPU.
- Explicit `providers: [...]` always wins.

A single `FaceAnalysis` instance is cached per `(model_pack, providers, det_size)` tuple, so within a warm worker, subsequent calls reuse the loaded models.

---

## License & attribution

This wrapper is provided under the same terms as the surrounding repository. InsightFace, the underlying models (SCRFD / ArcFace / antelopev2), and ONNX Runtime are subject to their own licenses — review them before deploying to production, particularly for any commercial use.
