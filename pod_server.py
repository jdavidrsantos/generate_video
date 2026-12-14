"""Serverless-compatible job API for running this worker on a GPU pod.

The Video Director backend talks to serverless with
  POST /run {"input": ...}        -> {"id", "status": "IN_QUEUE"}
  GET  /status/<id>               -> {"id", "status", "output"|"error", ...}
  POST /cancel/<id>               -> {"id", "status": "CANCELLED"}
and this server answers the same calls on a pod, so the backend only swaps
the base URL. Jobs run one at a time (one GPU), in arrival order.

Every call needs "Authorization: Bearer $POD_TOKEN": the pod's proxy URL is
public. Without POD_TOKEN the server refuses all jobs.

It also starts ComfyUI (local only, unless COMFY_PUBLIC=1) and restarts it
when the handler reports it was lost, which on serverless replaced the worker.

Run: python -u /pod_server.py   (PORT defaults to 8000)
"""

import hmac
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.getenv("PORT", "8000"))
TOKEN = os.getenv("POD_TOKEN", "").strip()
HANDLER_PATH = os.getenv("HANDLER_PATH", "/handler.py")
COMFY_MAIN = os.getenv("COMFY_MAIN", "/ComfyUI/main.py")
COMFY_ARGS = os.getenv("COMFY_ARGS", "--use-sage-attention").split()
COMFY_HOST = "0.0.0.0" if os.getenv("COMFY_PUBLIC") == "1" else "127.0.0.1"
KEEP_SECONDS = 24 * 3600
MAX_BODY = 32 * 1024 * 1024

jobs = {}
jobs_lock = threading.Lock()
pending = queue.Queue()
comfy = {"proc": None}


def log(message):
    print(f"[pod_server] {message}", flush=True)


def now_ms():
    return int(time.time() * 1000)


# ---------------------------------------------------------------- ComfyUI

def comfy_ready():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/", timeout=3):
            return True
    except Exception:
        return False


def start_comfy():
    if not os.path.exists(COMFY_MAIN):
        log(f"{COMFY_MAIN} not found; not starting ComfyUI")
        return
    old = comfy["proc"]
    if old and old.poll() is None:
        old.terminate()
        try:
            old.wait(30)
        except subprocess.TimeoutExpired:
            old.kill()
    log("starting ComfyUI")
    comfy["proc"] = subprocess.Popen(
        [sys.executable, COMFY_MAIN, "--listen", COMFY_HOST, "--port", "8188"]
        + COMFY_ARGS
    )
    for _ in range(300):
        if comfy_ready():
            log("ComfyUI is ready")
            return
        if comfy["proc"].poll() is not None:
            log(f"ComfyUI exited with {comfy['proc'].returncode}")
            return
        time.sleep(2)
    log("ComfyUI did not answer within 10 minutes")


def interrupt_comfy():
    try:
        request = urllib.request.Request(
            "http://127.0.0.1:8188/interrupt", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=5).close()
    except Exception as error:
        log(f"interrupt failed: {error}")


# ---------------------------------------------------------------- handler

def load_handler():
    """handler.py ends with runpod.serverless.start(...): run everything but
    that line, so its handler() can be called directly."""
    with open(HANDLER_PATH, encoding="utf-8") as source:
        code = "".join(
            line for line in source
            if not line.lstrip().startswith("runpod.serverless.start("))
    namespace = {"__name__": "handler", "__file__": HANDLER_PATH}
    sys.path.insert(0, os.path.dirname(HANDLER_PATH) or ".")
    exec(compile(code, HANDLER_PATH, "exec"), namespace)
    return namespace["handler"]


def run_jobs(handler):
    while True:
        job_id = pending.get()
        with jobs_lock:
            job = jobs.get(job_id)
            if not job or job["status"] != "IN_QUEUE":
                continue
            job["status"] = "IN_PROGRESS"
            job["startedAt"] = now_ms()
        log(f"job {job_id} started")
        output, error, refresh = None, None, False
        try:
            output = handler({"id": job_id, "input": job["input"]})
            if isinstance(output, dict) and output.get("error"):
                error = output["error"]
                refresh = output.get("refresh_worker") is True
        except Exception as failure:
            traceback.print_exc()
            error = f"{type(failure).__name__}: {failure}"
            refresh = not comfy_ready()
        with jobs_lock:
            job["executionTime"] = now_ms() - job["startedAt"]
            if job["status"] != "CANCELLED":
                if error is not None:
                    job["status"], job["error"] = "FAILED", error
                else:
                    job["status"], job["output"] = "COMPLETED", output
            job["finishedAt"] = now_ms()
        log(f"job {job_id} {job['status']} in {job['executionTime']} ms")
        if refresh:
            start_comfy()
        prune()


def prune():
    limit = now_ms() - KEEP_SECONDS * 1000
    with jobs_lock:
        for job_id in [k for k, j in jobs.items()
                       if j.get("finishedAt", now_ms()) < limit]:
            del jobs[job_id]


def public(job):
    body = {"id": job["id"], "status": job["status"],
            "delayTime": (job.get("startedAt") or now_ms()) - job["createdAt"]}
    if "executionTime" in job:
        body["executionTime"] = job["executionTime"]
    if job["status"] == "COMPLETED":
        body["output"] = job.get("output")
    if job["status"] == "FAILED":
        body["error"] = job.get("error")
    return body


# ---------------------------------------------------------------- HTTP

class Api(BaseHTTPRequestHandler):
    server_version = "pod-server"

    def log_message(self, fmt, *args):  # keep job payloads out of the log
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if not TOKEN:
            self.reply(503, {"error": "POD_TOKEN is not set on the pod"})
            return False
        given = self.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {TOKEN}".encode()):
            self.reply(401, {"error": "unauthorized"})
            return False
        return True

    def parts(self):
        return [p for p in self.path.split("?")[0].split("/") if p]

    def do_GET(self):
        parts = self.parts()
        if parts == ["health"]:
            return self.reply(200, {"ok": True, "comfy": comfy_ready()})
        if not self.authorized():
            return
        if len(parts) == 2 and parts[0] == "status":
            with jobs_lock:
                job = jobs.get(parts[1])
                body = public(job) if job else None
            return self.reply(200, body) if body else \
                self.reply(404, {"error": "job not found"})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        parts = self.parts()
        if not self.authorized():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self.reply(413, {"error": "body too large"})
        raw = self.rfile.read(length) if length else b"{}"
        if parts == ["run"]:
            try:
                payload = json.loads(raw or b"{}")
            except ValueError:
                return self.reply(400, {"error": "invalid JSON"})
            if not isinstance(payload, dict) or \
                    not isinstance(payload.get("input"), dict):
                return self.reply(400, {"error": "input is required"})
            job_id = f"{uuid.uuid4()}-pod"
            with jobs_lock:
                jobs[job_id] = {"id": job_id, "status": "IN_QUEUE",
                                "input": payload["input"],
                                "createdAt": now_ms()}
            pending.put(job_id)
            return self.reply(200, {"id": job_id, "status": "IN_QUEUE"})
        if len(parts) == 2 and parts[0] == "cancel":
            with jobs_lock:
                job = jobs.get(parts[1])
                if not job:
                    return self.reply(404, {"error": "job not found"})
                running = job["status"] == "IN_PROGRESS"
                if job["status"] in ("IN_QUEUE", "IN_PROGRESS"):
                    job["status"] = "CANCELLED"
                    job.setdefault("finishedAt", now_ms())
                body = {"id": job["id"], "status": job["status"]}
            if running:
                interrupt_comfy()
            return self.reply(200, body)
        self.reply(404, {"error": "not found"})


def boot():
    """ComfyUI and the handler load in the background: the API answers
    (and queues jobs) from the first second, so the pod looks alive."""
    try:
        if os.getenv("SKIP_COMFY") != "1":
            start_comfy()
        handler = load_handler()
    except BaseException:
        traceback.print_exc()
        log("could not load the handler; exiting so the pod restarts")
        os._exit(1)
    log("handler loaded; running jobs")
    run_jobs(handler)


def main():
    log("pod_server starting")
    if not TOKEN:
        log("WARNING: POD_TOKEN is not set; every job call will be refused")
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Api)
    threading.Thread(target=boot, daemon=True).start()
    log(f"listening on 0.0.0.0:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
