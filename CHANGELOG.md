# Changelog

All notable changes to SleepWakeKit are documented here.

## [0.1.0] - 2026-12-02

### Added

- Experimental `SleepWakeKit` and `SleepWakeAudio` Swift products under Apache 2.0 for bounded 30-second audio
  observations, wake plans with backup attempts, and an iOS microphone source.
- Spectral and time-resolved acoustic feature profiles, plus native causal linear, tree, GRU, and acoustic-convolution
  model imports with past-only context and reset behavior.
- Built-in whole-night morning model (`morning-v3.1`, 351 features with 100–7,500 Hz bandpass, adaptive spectral gating,
  spectral RRV, bedding-friction features, ±50 min ultradian context, and 5-epoch smoothing), accelerated with Apple
  `vDSP`/`vForce` and built incrementally during overnight capture.
- On-device snoring detector (`SnoreModel` / `snore-v1`) scored alongside morning stages in `MorningReading` and stored
  in `SleepNight.Morning`.
- Structured `MorningReading.Failure` errors, progress reporting, initial 3-second ambient room-level event in
  `OvernightAudio`, and `phoneUnlocked` awake markers in `SleepNight`.
- `SleepNightStore` with atomic observations, model and marker history, optional Health references, interrupted-export
  recovery, and explicitly consented local lossless audio capture.
- Subject-separated PSG-Audio training and evaluation tools, native/Python parity checks, home-night fine-tuning with
  held-back nights and lab regression gates, and optional teacher/student scripts.

### Security

- Audio recording remains opt-in and separate from observation data, with explicit host-controlled export and no
  automatic upload.
- Research admission rules preserve participant exclusions and keep reserved final-test cohorts out of fitting and
  home fine-tuning; no research tool approves a model for alarm timing.
