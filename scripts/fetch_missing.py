"""Slowly re-fetch GDP500 files that are missing, backing off when Drive rate-limits."""
import os
import sys
import time

import gdown

FOLDER_ID = "1rJl1VKGFGk9YKK82iAJOrgigZUjq9CV7"
out_dir = sys.argv[1]

files = gdown.download_folder(id=FOLDER_ID, skip_download=True, quiet=True)
missing = [f for f in files if not os.path.exists(os.path.join(out_dir, os.path.basename(f.path)))]
print(f"{len(missing)} missing", flush=True)

delay = 3
for i, f in enumerate(missing):
    dest = os.path.join(out_dir, os.path.basename(f.path))
    for attempt in range(8):
        try:
            ok = gdown.download(id=f.id, output=dest + ".part", quiet=True)
        except Exception as e:  # gdown raises FileURLRetrievalError when rate-limited
            ok = None
            print(f"error on {f.path}: {type(e).__name__}", flush=True)
        if ok and os.path.exists(dest + ".part") and os.path.getsize(dest + ".part") > 0:
            os.replace(dest + ".part", dest)
            delay = max(3, delay * 0.8)
            break
        wait = min(600, 60 * 2 ** attempt)
        print(f"rate-limited on {f.path}, waiting {wait}s", flush=True)
        time.sleep(wait)
    else:
        print(f"GAVE UP on {f.path}", flush=True)
    if i % 20 == 0:
        print(f"{i + 1}/{len(missing)} done", flush=True)
    time.sleep(delay)
print("finished", flush=True)
