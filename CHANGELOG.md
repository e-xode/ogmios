# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/). The version is the git tag.

## [1.2.0] - 2027-01-02

### Removed

- The English voice (`alba`) and its model are no longer in the published image: text in English is read by the French
  voice, hard to understand, and its numbers and signs are said in French. An image built with
  `--build-arg ENGLISH=1` keeps both.
- `GET /v1/models` no longer lists `pocket-tts-english`. A request that names it, or the voice `alba`, is still accepted
  and read by the French voice.
