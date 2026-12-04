# Audio Spectrum Overlay filter

This is the first prototype of an OBS Studio video filter that:

- lets the user select an OBS audio source by name;
- captures the selected source's audio in an OBS audio callback;
- computes a 512-sample Hann-windowed FFT;
- renders a live spectrum panel with colored FFT bars on the filtered video source;
- exposes three configurable frequency bands and overlay height/opacity;
- lets each frequency band drive a selectable artistic transformation.

The three bands are currently visualized with a cohesive light-green/mint palette inside an inset lower-panel overlay. The later transformation stage can reuse these band values to drive graphics parameters.

Each band can currently select `None`, `Tint`, `Brightness`, `Pulse zoom`, `Wave distortion`, `Chromatic shift`, `Posterize`, `Solarize`, `Neon edge`, `Vignette`, `Scanlines`, `Mirror`, or `Pixelate`. Band levels use a `-60 dBFS` to `0 dBFS` display range, with `0 dBFS` at the top of the spectrum panel. The `Transformation smoothing` property applies temporal smoothing to the band levels driving the artistic effects; `0` is immediate and higher values respond more slowly. `Display spectrum analysis panel` can hide the panel without disabling the audio analysis or transformations.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j2
```

The build is intentionally isolated. It does not install into OBS.

## Current prototype limitation

The OBS source audio callback API supplies audio sample buffers without an explicit format field. This prototype consumes the first callback plane as float samples, which matches the normal OBS float-planar audio path. The next iteration should add a format/channel validation path if support for non-float source callbacks is required.
