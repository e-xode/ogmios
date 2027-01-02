# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/). The version is the git tag.

## [1.3.0] - 2027-01-02

### Added

- `stream_format: "audio"` on `POST /v1/audio/speech` sends the sound while it is made.
- `Server-Timing` on both audio routes, readable by browser apps; the log gives waiting and decoding times.

### Changed

- A 16 kHz mono 16-bit WAV is read without ffmpeg, which shortens short dictations by about a tenth of a second.

### Fixed

- An error met after a client has left is logged by its type only: its message could quote the text being read.

## [1.2.0] - 2027-01-02

### Removed

- The English voice (`alba`) and its model are no longer in the published image: text in English is read by the French
  voice, hard to understand, and its numbers and signs are said in French. An image built with
  `--build-arg ENGLISH=1` keeps both.
- `GET /v1/models` no longer lists `pocket-tts-english`. A request that names it, or the voice `alba`, is still accepted
  and read by the French voice.
