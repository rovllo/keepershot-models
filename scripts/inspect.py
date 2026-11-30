"""List the files (and sizes) of the candidate model repositories on Hugging Face."""
import json, sys, urllib.request

REPOS = sys.argv[1:]
for repo in REPOS:
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            items = json.load(r)
    except Exception as e:
        print(f"## {repo}: ERROR {e}")
        continue
    print(f"## {repo}")
    for it in items:
        if it.get("type") == "file":
            size = it.get("lfs", {}).get("size") or it.get("size") or 0
            print(f"  {it['path']:60s} {size/1e6:10.1f} MB")
    try:
        with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60) as r:
            info = json.load(r)
        print("  license:", (info.get("cardData") or {}).get("license"), "| tags:", [t for t in info.get("tags", []) if t.startswith("license")])
    except Exception as e:
        print("  info error", e)
