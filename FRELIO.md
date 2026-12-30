# Frelio CUDA build

The Frelio branch is based on [animejanai-inference](https://github.com/the-database/animejanai-inference/tree/916b7418cb597270e8c296794f75208210c3330e). The upstream C API is unchanged. The changes are in the inference implementation and the Windows build helper. Frelio keeps playback rules, frame scheduling and DirectShow integration in separate projects.

Use PowerShell 7, Visual Studio 2022 C++ x64, CMake, Ninja and CUDA Toolkit 13.4. Run `./Build-Frelio.ps1 -Toolkit $env:CUDA_PATH` from this checkout. Choose a separate output using -Destination. The output has a manifest and build/aji.dll and build/aji_cuda.dll. Only the two native targets are built. No models are included.

RIFE 4.25 selects its optimized layout and kernels by the current CUDA device. TMA-specific options are confined to SM 120. To run a control, start a clean player process with FRELIO_RIFE_NATIVE=0 and FRELIO_RIFE_KERNEL=0. Unset both variables to restore automatic selection. The Frelio packaging script also accepts -UpstreamAji to compare against the original upstream binaries.

Upstream authors retain their rights to animejanai-inference. The main application’s MIT license applies only to Frelio’s own code.
