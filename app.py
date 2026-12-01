"""
Cloud-Based Distributed File Chunking and Retrieval Simulator

Flow:
  UPLOAD:  file -> split into fixed-size blocks -> hash each block (SHA-256)
           -> store each block as its own S3 object -> store a manifest.json
  RETRIEVE: read manifest -> fetch every block in order -> verify hashes
           -> join blocks -> verify whole-file hash -> send file back

If S3_BUCKET is not set, a local folder (./fake_s3) is used instead,
so you can test everything before touching AWS.
"""
import os
import io
import json
import hashlib
import uuid
import math
import threading
from datetime import datetime

from flask import Flask, request, render_template, send_file, redirect, url_for, flash, jsonify

BLOCK_SIZE = int(os.getenv("BLOCK_SIZE_KB", "256")) * 1024   # default 256 KB
BUCKET = os.getenv("S3_BUCKET")                              # e.g. my-chunk-bucket

app = Flask(__name__, template_folder=".")
app.secret_key = "dev-secret"


# --------------------------------------------------------------------------
# Storage layer: Amazon S3 (real) or local folder (fallback)
# --------------------------------------------------------------------------
class S3Storage:
    def __init__(self, bucket):
        import boto3  # uses credentials from `aws configure` or env vars
        self.s3 = boto3.client("s3")
        self.bucket = bucket
        self.name = f"Amazon S3 (bucket: {bucket})"

    def put(self, key, data: bytes):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def list_manifest_keys(self):
        keys = []
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith("manifest.json"):
                    keys.append(obj["Key"])
        return keys


class LocalStorage:
    def __init__(self, root="fake_s3"):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.name = f"Local folder ./{root} (simulated S3)"

    def put(self, key, data: bytes):
        path = os.path.join(self.root, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)

    def get(self, key) -> bytes:
        with open(os.path.join(self.root, key), "rb") as f:
            return f.read()

    def list_manifest_keys(self):
        keys = []
        for folder, _, files in os.walk(self.root):
            for fn in files:
                if fn == "manifest.json":
                    full = os.path.join(folder, fn)
                    keys.append(os.path.relpath(full, self.root).replace(os.sep, "/"))
        return keys


storage = S3Storage(BUCKET) if BUCKET else LocalStorage()


# --------------------------------------------------------------------------
# Core logic: split, identify, reconstruct
# --------------------------------------------------------------------------
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_into_blocks(data: bytes, block_size: int = BLOCK_SIZE):
    """Yield (index, bytes) pairs. The last block may be smaller."""
    for i, start in enumerate(range(0, len(data), block_size)):
        yield i, data[start:start + block_size]


def upload_file(filename: str, data: bytes, progress=None) -> dict:
    """progress(done, total) is called after each block is stored."""
    file_id = uuid.uuid4().hex[:12]
    blocks = []
    total = math.ceil(len(data) / BLOCK_SIZE)
    for idx, chunk in split_into_blocks(data):
        key = f"{file_id}/block_{idx:05d}.part"      # block identification
        storage.put(key, chunk)                       # each block = 1 S3 object
        blocks.append({"index": idx, "key": key,
                       "size": len(chunk), "sha256": sha256(chunk)})
        if progress:
            progress(idx + 1, total)

    manifest = {
        "file_id": file_id,
        "filename": filename,
        "original_size": len(data),
        "block_size": BLOCK_SIZE,
        "num_blocks": len(blocks),
        "file_sha256": sha256(data),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "storage": storage.name,
        "blocks": blocks,
    }
    storage.put(f"{file_id}/manifest.json", json.dumps(manifest, indent=2).encode())
    return manifest


def load_manifest(file_id: str) -> dict:
    return json.loads(storage.get(f"{file_id}/manifest.json"))


def reconstruct_file(file_id: str, progress=None):
    """Fetch blocks in order, verify each, join them. Returns (bytes, manifest, ok).
    progress(done, total) is called after each block is fetched."""
    m = load_manifest(file_id)
    parts = []
    total = len(m["blocks"])
    for n, b in enumerate(sorted(m["blocks"], key=lambda x: x["index"]), start=1):
        chunk = storage.get(b["key"])
        if sha256(chunk) != b["sha256"]:
            raise ValueError(f"Block {b['index']} is corrupted!")
        parts.append(chunk)
        if progress:
            progress(n, total)
    data = b"".join(parts)
    ok = sha256(data) == m["file_sha256"]
    return data, m, ok


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.1f} TB"


app.jinja_env.filters["human"] = human


# --------------------------------------------------------------------------
# Web routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    files = []
    for key in storage.list_manifest_keys():
        files.append(json.loads(storage.get(key)))
    files.sort(key=lambda m: m["uploaded_at"], reverse=True)
    return render_template("index.html", files=files, storage_name=storage.name,
                           block_kb=BLOCK_SIZE // 1024)


# Background jobs let the browser poll for progress while blocks are processed.
JOBS = {}


def _start_job(target, total):
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"state": "running", "done": 0, "total": total, "error": None}

    def progress(done, total_):
        JOBS[job_id]["done"], JOBS[job_id]["total"] = done, total_

    def run():
        try:
            target(JOBS[job_id], progress)
            JOBS[job_id]["state"] = "done"
        except Exception as e:  # shown to the user in the progress bar
            JOBS[job_id]["state"] = "error"
            JOBS[job_id]["error"] = str(e)

    threading.Thread(target=run, daemon=True).start()
    return job_id


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Choose a file first."), 400
    data = f.read()
    if not data:
        return jsonify(error="The file is empty."), 400
    name = f.filename

    def work(job, progress):
        job["file_id"] = upload_file(name, data, progress)["file_id"]

    return jsonify(job_id=_start_job(work, math.ceil(len(data) / BLOCK_SIZE)))


@app.route("/prepare/<file_id>", methods=["POST"])
def prepare(file_id):
    def work(job, progress):
        data, m, ok = reconstruct_file(file_id, progress)
        if not ok:
            raise ValueError("File hash mismatch after reconstruction")
        job["data"], job["filename"] = data, m["filename"]

    return jsonify(job_id=_start_job(work, 1))


@app.route("/progress/<job_id>")
def progress(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="Unknown job"), 404
    return jsonify(state=job["state"], done=job["done"], total=job["total"], error=job["error"])


@app.route("/fetch/<job_id>")
def fetch(job_id):
    job = JOBS.pop(job_id, None)
    if not job or job["state"] != "done" or "data" not in job:
        return "Not ready", 404
    return send_file(io.BytesIO(job["data"]), as_attachment=True, download_name=job["filename"])


# Plain download without a progress bar (kept as a fallback).
@app.route("/download/<file_id>")
def download(file_id):
    data, m, ok = reconstruct_file(file_id)
    if not ok:
        return "Reconstruction failed: file hash mismatch", 500
    return send_file(io.BytesIO(data), as_attachment=True, download_name=m["filename"])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
