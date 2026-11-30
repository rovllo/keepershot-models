# KeeperShot models

Downloadable AI packs for KeeperShot's smart tags and text search, mirrored
from their original publishers so the app can fetch them from GitHub.

| Pack | Model | Licence |
|---|---|---|
| English | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) (ONNX export by [Xenova](https://huggingface.co/Xenova/siglip-base-patch16-224)) | Apache-2.0 |
| Multilingual | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) (ONNX export by [onnx-community](https://huggingface.co/onnx-community)) | Apache-2.0 |
| Runtime | [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT |

Each release has a `manifest.json` with every file's size and SHA-256; the app
checks them before use. Files are published by the `Models` workflow.
