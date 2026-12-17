# tg-transcribe

Public part (script + GitHub Actions workflow only).

- Input videos and all transcripts live in a **private** repository.
- This repository stores no media and no transcription text.
- A workflow run is dispatched with an opaque 12-hex `job_id`; public logs contain
  only that id and numeric progress (no file names, no transcript text).
- Transcripts are committed directly to the private repository from the runner.
