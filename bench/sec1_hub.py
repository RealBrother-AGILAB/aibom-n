"""Hub sources for SEC1: small text parts are downloaded, LFS / pickle / executable files are only hashed from the
Hub's LFS metadata (never downloaded, never opened). GGUF metadata is read with a byte-range request."""
import time

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

from aibom_n.components import EXEC_EXT, PICKLE_EXT, MapSource

NEEDED = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
          "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json"}    # what components.collect reads
api = HfApi()


def _retry(f, *a, tries=4, **k):
    for i in range(tries):
        try:
            return f(*a, **k)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def hub_source(repo, revision=None, cache="/home/claude/sec1/hubcache", max_small=20 << 20, known=None):
    """known: {git blob id: bytes} of files already held (same blob = same bytes), to skip downloads."""
    info = _retry(api.model_info, repo, revision=revision, files_metadata=True)
    data, hashes, skipped = {}, {}, []
    for s in info.siblings:
        f, low = s.rfilename, s.rfilename.lower()
        if any(p.startswith(".") for p in f.split("/")):
            continue
        if low.endswith(PICKLE_EXT + EXEC_EXT):
            if s.lfs:
                hashes[f] = s.lfs.sha256                    # LFS object id is the file's SHA-256: no download
            else:                                           # small non-LFS: download, hash the bytes, never open
                import hashlib
                p = _retry(hf_hub_download, repo, f, revision=info.sha, cache_dir=cache)
                hashes[f] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        elif (f in NEEDED or low.endswith(".py")) and (s.size or 0) <= max_small:
            if known and s.blob_id in known:
                data[f] = known[s.blob_id]
                continue
            p = _retry(hf_hub_download, repo, f, revision=info.sha, cache_dir=cache)
            data[f] = open(p, "rb").read()
        else:
            skipped.append(f)
    return MapSource(data, hashes), info


def gguf_head(repo, fname, revision=None, nbytes=24 << 20):
    url = hf_hub_url(repo, fname, revision=revision)
    r = _retry(requests.get, url, headers={"Range": f"bytes=0-{nbytes - 1}"}, timeout=120)
    r.raise_for_status()
    return r.content
