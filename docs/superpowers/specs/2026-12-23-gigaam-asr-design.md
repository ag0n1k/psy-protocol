# GigaAM-v4 as the main recogniser, Whisper as the second opinion

## Why

Whisper on real sessions still gets about one word in five wrong and drops part of the
therapist's short lines. GigaAM-v4 is trained on Russian speech and makes fewer errors on the
same recordings. When the first result is poor, the user needs a retry that really differs.

## Goals

- Main result comes from GigaAM-v4, with punctuation, words assigned to speakers one by one.
- One retry button. Its label says nothing about engines: users do not know the names.
- Swap К↔Т, timed text and raw text always refer to the result the user saw last.

## Non-goals / anti-goals

- No new diarization model in this change (Nemotron is a separate decision).
- No Qwen button. Qwen stays available in the CLI only.
- No silent fallback from GigaAM to Whisper: a failure must reach psy-watch.

## Approaches

GigaAM accepts short pieces of speech, so the recording has to be cut first. Measured on the
five annotated sessions (105 min), all with the diarization now in production:

| Where to cut | Wrong speaker | WER | Missed words | Therapist words kept |
|---|---|---|---|---|
| A: by finished diarization segments | 3.9% | 20.1% | 8.5% | 85% |
| **B: by pauses, before segments are filtered (chosen)** | 4.7% | 19.0% | 6.5% | 88% |
| Production today (Whisper) | 5.1% | 20.9% | 8.2% | 83% |

C, one piece per speaker turn, was measured on sessions 1 and 2 only: WER 23.0% against 18.7%
for B on the same two.

A loses speech because diarization drops everything shorter than 0.5 s. B was measured with a
separate copy of the pyannote model, which is not needed: speech regions from our own
segmentation cover 98.8% of the words B found (sessions 1 and 2).

## Design

### Pipeline

1. ffmpeg preprocessing, unchanged.
2. Diarization, now first. The segmentation step also stores speech regions, taken from the
   frame scores before segments shorter than 0.5 s are dropped.
3. Recognition. GigaAM: regions are joined over pauses up to 0.7 s, padded by 0.2 s and cut at
   the quietest point when longer than 28 s; the result is words with timestamps.
   Whisper (retry): unchanged, whole file.
4. Alignment. GigaAM words get speakers through the existing `build_replicas_from_words`,
   without word smoothing: it was made for imprecise Whisper timings and swallowed one- and
   two-word answers (247 replicas with it, 331 without, 346 in the annotated transcripts).
   Whisper keeps the current majority vote per segment.
5. Role mapping, merge and DOCX/TXT, unchanged.

Each engine has its own cache file, so switching between results is instant and never
recomputes diarization.

### Bot

- "Попробовать иначе" switches to the other engine; pressing it again returns the first result
  from cache.
- The session remembers the engine and whether roles are swapped; both survive a restart
  through `sessions.json`. A session file without these fields means "main engine, not swapped".

### Dependencies

`onnx-asr==0.13.0` with `onnxruntime`, installed into `~/venv/psy`; no existing package
changes. Model: `istupakov/gigaam-v4-onnx`, int8, MIT, about 260 MB, downloaded once before the
restart. CPU only, 4 threads.

## Acceptance before production

Real pipeline on the five annotated sessions, compared with production today
(wrong speaker 5.1%, WER 20.9%, therapist words kept 83%, roles guessed 5 of 5):
no metric may get worse, WER must be at most 19.5%. Then a synthetic clip through the whole
path on the production host, before the restart.

Result on 2026-12-23: wrong speaker 4.4%, WER 19.1%, therapist words kept 87%, roles guessed
5 of 5. Accepted.
