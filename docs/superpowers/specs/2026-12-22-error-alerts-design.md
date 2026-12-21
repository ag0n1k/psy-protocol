# Error type in usage stats + psy-watch alerts

## Why

From 2026-10-20 to 2026-11-01 every audio upload failed on `libtorchcodec` while the bot
process and the watchdog looked healthy. 39 failures, 14 users, nobody noticed for 12 days.
`/stats` showed only a bare error count, the cause had to be dug out of `logs/bot.log`.

## Goals

- `/stats` keeps the error count meaningful: old incidents stop hanging in "all time".
- Each failed processing records what failed, in a structured form.
- A failure or a watchdog recovery reaches the owner in Telegram within minutes.

## Non-goals / anti-goals

- psy-protocol knows nothing about alerting: no second bot token, no alert settings.
- No dead-man "nothing processed for N hours": usage is too sparse, it would page at night.
- No alert flood: the October incident must not turn into 39 messages.

## Approaches

- **A (chosen): watcher reads `stats/events.jsonl` + `logs/watchdog.log`.** `events.jsonl`
  is append-only and never rotated, one JSON line per event, so the watcher only keeps a
  byte offset. `watchdog.log` already writes `WARN`/`ERROR`/`INFO recovery finished`.
- B: parse tracebacks from `logs/bot.log`. Couples the watcher to log format; the file
  rotates at 10 MB, lines can be lost on the boundary.
- Rejected earlier: psy-protocol sends alerts itself with the Watcher token from `.env`.
  Two bots in one deployment, systems stop being independent.

## Design

### psy-protocol

- `processed` events with `ok: false` get `error`: `"<ExcType>: <first line of message>"`,
  truncated to 120 chars.
- `/stats` "Всё время" block no longer shows the error count; the 1/7/30-day windows do.

### link-care (separate repo, `~/work/own/link-care` on mini)

- `watch/psy.py` + `watch/psy.sh` + `launchd/com.ag0n1k.psy-watch.plist`, every 300 s.
- Reads new lines of both files from a stored byte offset; state in
  `${LINK_CARE_STATE:-~/.local/state/link-care}/psy/`. File shrank → read from 0.
  No state yet → seek to the end, never replay history.
- Pipeline failure → alert with error text and time. Same `error` at most once per hour;
  the next alert carries "ещё N таких" for suppressed ones.
- Watchdog → "начал восстановление" (`WARN ... starting recovery`), "не смог: …"
  (`ERROR ...`), "восстановил" (`INFO recovery finished`).
- Sends via existing `linkcare/notify.py` (Watcher bot). psy-protocol path from
  `PSY_PROTOCOL_DIR`, default `~/work/own/psy-protocol`.

## Calls made by the builder

- `error` may contain a file path with a chat_id; acceptable, the file is local and the
  alert goes to the owner only.
- Interval 5 min.
