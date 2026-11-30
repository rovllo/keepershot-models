"""Download the AI pack files, check them, and describe them in manifest.json.

Usage: python scripts/publish.py OUT_DIR
Everything that ends up in OUT_DIR is uploaded to the release.
"""
import hashlib
import io
import json
import os
import struct
import sys
import tarfile
import urllib.request
import zipfile

OUT = sys.argv[1]
HF = "https://huggingface.co"
REPO = os.environ.get("GITHUB_REPOSITORY", "rovllo/keepershot-models")
TAG = os.environ.get("TAG", "v1")

PACKS = {
    "en": {
        "name": "English",
        "base": "google/siglip-base-patch16-224",
        "onnx": "Xenova/siglip-base-patch16-224",
        "files": {
            "vision": "onnx/vision_model_quantized.onnx",
            "text": "onnx/text_model_quantized.onnx",
            "tokenizer": "tokenizer.json",
            "preprocessor": "preprocessor_config.json",
        },
        "multilingual": False,
        # SigLIP was trained on lower-cased text only in v2.
        "lowercase": False,
    },
    "multi": {
        "name": "Multilingual",
        "base": "google/siglip2-base-patch16-224",
        "onnx": "onnx-community/siglip2-base-patch16-224-ONNX",
        "files": {
            "vision": "onnx/vision_model_quantized.onnx",
            "text": "onnx/text_model_quantized.onnx",
            "tokenizer": "tokenizer.json",
            "preprocessor": "preprocessor_config.json",
        },
        "multilingual": True,
        "lowercase": True,
    },
}


def get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "keepershot-models", **(headers or {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "keepershot-models"})
    h = hashlib.sha256()
    size = 0
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def describe(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return os.path.getsize(path), h.hexdigest()


def safetensors_scalars(repo, names):
    """Read a few scalar tensors from a safetensors file with HTTP range requests."""
    url = f"{HF}/{repo}/resolve/main/model.safetensors"
    n = struct.unpack("<Q", get(url, {"Range": "bytes=0-7"}))[0]
    header = json.loads(get(url, {"Range": f"bytes=8-{7 + n}"}))
    out = {}
    for name in names:
        meta = header[name]
        start, end = meta["data_offsets"]
        assert meta["dtype"] == "F32", meta
        raw = get(url, {"Range": f"bytes={8 + n + start}-{8 + n + end - 1}"})
        out[name] = struct.unpack("<f", raw[:4])[0]
    return out


def asset_url(name):
    return f"https://github.com/{REPO}/releases/download/{TAG}/{name}"


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = {"version": TAG, "packs": {}, "runtime": {}}

    for key, p in PACKS.items():
        files = {}
        for role, src in p["files"].items():
            ext = os.path.splitext(src)[1]
            name = f"{key}-{role}{ext}"
            size, sha = download(f"{HF}/{p['onnx']}/resolve/main/{src}", os.path.join(OUT, name))
            files[role] = {"name": name, "url": asset_url(name), "size": size, "sha256": sha}
            print(f"{name}: {size / 1e6:.1f} MB")
        pre = json.load(open(os.path.join(OUT, files["preprocessor"]["name"])))
        logits = safetensors_scalars(p["base"], ["logit_scale", "logit_bias"])
        manifest["packs"][key] = {
            "name": p["name"],
            "model": p["base"],
            "multilingual": p["multilingual"],
            "lowercase": p["lowercase"],
            # Probability of a match: sigmoid(exp(logit_scale) * cosine + logit_bias).
            "logitScale": logits["logit_scale"],
            "logitBias": logits["logit_bias"],
            "imageSize": pre.get("size", {}).get("height", 224),
            "mean": pre.get("image_mean", [0.5, 0.5, 0.5]),
            "std": pre.get("image_std", [0.5, 0.5, 0.5]),
            "maxTokens": 64,
            "files": files,
            "bytes": sum(f["size"] for r, f in files.items()),
        }

    # ONNX Runtime, from Microsoft's latest release.
    rel = json.loads(get("https://api.github.com/repos/microsoft/onnxruntime/releases/latest"))
    version = rel["tag_name"].lstrip("v")
    assets = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
    targets = {
        "win-x64": (f"onnxruntime-win-x64-{version}.zip", f"onnxruntime-win-x64-{version}/lib/onnxruntime.dll", "onnxruntime-win-x64.dll"),
        "linux-x64": (f"onnxruntime-linux-x64-{version}.tgz", f"onnxruntime-linux-x64-{version}/lib/libonnxruntime.so.{version}", "libonnxruntime-linux-x64.so"),
    }
    license_saved = False
    for plat, (archive, inner, name) in targets.items():
        data = get(assets[archive])
        if archive.endswith(".zip"):
            z = zipfile.ZipFile(io.BytesIO(data))
            blob = z.read(inner)
            lic = z.read(f"onnxruntime-win-x64-{version}/LICENSE")
        else:
            t = tarfile.open(fileobj=io.BytesIO(data))
            blob = t.extractfile(inner).read()
            lic = None
        open(os.path.join(OUT, name), "wb").write(blob)
        size, sha = describe(os.path.join(OUT, name))
        manifest["runtime"][plat] = {"version": version, "name": name, "url": asset_url(name), "size": size, "sha256": sha}
        if lic and not license_saved:
            open(os.path.join(OUT, "onnxruntime-LICENSE.txt"), "wb").write(lic)
            license_saved = True
        print(f"{name}: ONNX Runtime {version}, {size / 1e6:.1f} MB")

    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    lines = [f"# AI packs {TAG}", ""]
    for key, p in manifest["packs"].items():
        lines.append(f"- **{p['name']}** ({p['model']}, Apache-2.0): {p['bytes'] / 1e6:.0f} MB, logit scale {p['logitScale']:.4f}, bias {p['logitBias']:.4f}")
    lines.append(f"- **ONNX Runtime** {version} (MIT)")
    open(os.path.join(OUT, "NOTES.md"), "w").write("\n".join(lines) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
