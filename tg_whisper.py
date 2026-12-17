#!/usr/bin/env python3
"""Transcribe one queued video that lives in a PRIVATE GitHub repository.

Public logs never contain file names, paths or transcript text: only an opaque
job id and generic progress numbers.
"""
import json
import os
import re
import subprocess
import sys
import time
import datetime
import traceback
from pathlib import Path

import requests

API = "https://api.github.com"
PRIVATE_REPO = os.environ.get("TG_PRIVATE_REPO", "VDCasper/tg-transcribe-archive")
TOKEN = os.environ.get("GH_TOKEN", "")
MODEL_NAME = os.environ.get("TG_MODEL", "large-v3-turbo")
JOB = os.environ.get("JOB_ID", "")
ARCHIVE = Path(sys.argv[1] if len(sys.argv) > 1 else "archive")
HDRS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
    "User-Agent": "tg-transcribe-bot",
    "X-GitHub-Api-Version": "2022-11-28",
}


def log(msg):
    print(msg, flush=True)


def git(*args, check=True):
    r = subprocess.run(
        ["git", "-C", str(ARCHIVE), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {(r.stderr or r.stdout)[-400:]}")
    return r


def safe_stem(name):
    stem = Path(name).stem
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", stem).strip(". ")
    return (stem[:120] or "video")


def download_asset(asset_id, dest):
    with requests.get(
        f"{API}/repos/{PRIVATE_REPO}/releases/assets/{asset_id}",
        headers={**HDRS, "Accept": "application/octet-stream"},
        stream=True,
        timeout=(30, 300),
        allow_redirects=True,
    ) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)


def fmt_ts(sec, srt=False):
    sec = max(0.0, float(sec))
    if srt:
        ms = int(round(sec * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    t = int(sec)
    h, t = divmod(t, 3600)
    m, t = divmod(t, 60)
    return f"{h:02d}:{m:02d}:{t:02d}"


def ensure_unique_stem(stem, job):
    tdir = ARCHIVE / "transcripts"
    cand = stem
    n = 1
    while (tdir / f"{cand}.txt").exists():
        jf = ARCHIVE / "jobs" / f"{job}.json"
        try:
            cur = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
        if cur.get("result_stem") == cand:
            return cand
        n += 1
        cand = f"{stem}_{n}"
    return cand


def main():
    if not re.fullmatch(r"[0-9a-f]{12}", JOB):
        log("invalid job id")
        return 2
    if not TOKEN:
        log("missing token")
        return 2
    job_path = ARCHIVE / "jobs" / f"{JOB}.json"
    if not job_path.exists():
        log(f"job {JOB}: metadata not found")
        return 2
    meta = json.loads(job_path.read_text(encoding="utf-8"))
    if meta.get("status") == "done" and (ARCHIVE / "transcripts").exists():
        log(f"job {JOB}: already done")
        return 0

    stem = safe_stem(meta.get("filename", "video"))
    stem = ensure_unique_stem(stem, JOB)
    meta["result_stem"] = stem
    meta["status"] = "running"
    meta["started_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    meta["model"] = MODEL_NAME
    job_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"job {JOB}: downloading input")
    tmp = Path("/tmp") / f"{JOB}_input"
    try:
        download_asset(int(meta["asset_id"]), tmp)
        log(f"job {JOB}: input ready ({tmp.stat().st_size} bytes)")

        from faster_whisper import WhisperModel

        threads = int(os.environ.get("TG_THREADS", "4"))
        model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=threads)
        segments, info = model.transcribe(
            str(tmp),
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=True,
        )
        duration = float(getattr(info, "duration", 0) or 0)
        language = getattr(info, "language", "?")
        lang_prob = float(getattr(info, "language_probability", 0) or 0)
        meta["duration_sec"] = round(duration, 1)
        meta["language"] = language
        meta["language_probability"] = round(lang_prob, 3)
        log(f"job {JOB}: language={language} p={lang_prob:.2f} duration={duration:.0f}s")

        txt_lines = []
        srt_blocks = []
        last_report = time.time()
        idx = 0
        for s in segments:
            text = s.text.strip()
            if not text:
                continue
            idx += 1
            txt_lines.append(f"[{fmt_ts(s.start)}] {text}")
            srt_blocks.append(
                f"{idx}\n{fmt_ts(s.start, True)} --> {fmt_ts(s.end, True)}\n{text}\n"
            )
            now = time.time()
            if now - last_report >= 60:
                pct = min(100.0, (float(s.end) / duration * 100.0) if duration else 0.0)
                log(f"job {JOB}: progress {pct:5.1f}%  {fmt_ts(s.end)}/{fmt_ts(duration)}  seg={idx}")
                last_report = now

        tdir = ARCHIVE / "transcripts"
        tdir.mkdir(parents=True, exist_ok=True)
        header = (
            f"{meta.get('filename', '')}\n"
            f"model: {MODEL_NAME} | lang: {language} ({lang_prob:.2f}) | duration: {fmt_ts(duration)}\n\n"
        )
        (tdir / f"{stem}.txt").write_text(header + "\n".join(txt_lines) + "\n", encoding="utf-8")
        (tdir / f"{stem}.srt").write_text("\n".join(srt_blocks), encoding="utf-8")
        meta["segments"] = idx
        meta["lines"] = len(txt_lines)
        meta["status"] = "done"
        meta["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        job_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"job {JOB}: done ({idx} segments)")
    except Exception as e:  # details stay in the private repo only
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        meta["traceback"] = traceback.format_exc()[-3000:]
        meta["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        job_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"job {JOB}: failed; details in private job record")
        git("add", "-A", check=False)
        commit_and_push()
        return 1
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass

    git("add", "-A")
    commit_and_push()
    return 0


def commit_and_push():
    if not git("config", "user.email", check=False).stdout.strip():
        git("config", "user.email", "actions@users.noreply.github.com")
    if not git("config", "user.name", check=False).stdout.strip():
        git("config", "user.name", "github-actions[bot]")
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return
    git("commit", "-q", "-m", f"result {JOB}")
    for attempt in range(8):
        r = git("pull", "--rebase", "-q", "origin", "main", check=False)
        if r.returncode != 0:
            git("rebase", "--abort", check=False)
        p = git("push", "-q", "origin", "HEAD:main", check=False)
        if p.returncode == 0:
            return
        time.sleep(2 + attempt * 3)
    raise RuntimeError("could not push result to private repo")


if __name__ == "__main__":
    sys.exit(main())
