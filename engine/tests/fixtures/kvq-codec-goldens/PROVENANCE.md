# Provenance of `kvq-codec-goldens.txt`

The golden file is the verbatim standard output of `driver.cpp` in this directory. It was recorded once on 2026-12-04 on the host (glibc 2.42), reproduced on 2026-12-05 in the project's gates image (glibc 2.35, byte-identical), and recorded a second time (`../kvq-codec-goldens-glibc-2.31.txt`) in the project's CUDA cross-build image (glibc 2.31), whose libc differs in the last bits of three arrays. It records every output array of the KVQ codec CPU reference as an FNV-1a 64 digest of its raw little-endian bytes. It also records the two error sums as raw IEEE doubles.

## Reference

- Repository: `https://github.com/JetBrains-Hardware/llama.cpp`, branch `inkling2-mini-500k`.
- Commit: `77ca8d537bdba8ef3216596e7c84bdebed858b76`.
- Files compiled or included, with their git blob ids and SHA-256 at that commit:

| File | Git blob | SHA-256 |
|---|---|---|
| `src/llama-kvq-codec.cpp` | `ed9556c63caa81a43ee863fcb476624ad95347b7` | `51499e76a4b320f9b187801b2905ec63143bee0b72b087977f768891567b7fff` |
| `src/llama-kvq-pack.cpp` | `5a92954dcd46fa457cf167bcc3db35712623b8dd` | `2fb684474b7714cc93009955390b8fedb2f733b19ded15e00692a3b35309f76e` |
| `tests/kvq-ref.h` (included) | `f7ee23289d05f7b85699a454f7fb57b87429443b` | `821da35a42b287919d0cd9df19c888a4920210134f9e1830619bb710eedb3793` |

## Build

    g++ -O2 -std=c++17 -ffp-contract=off -mavx2 -mf16c -I <clone>/include -I <clone>/ggml/include -I <clone>/src -I <clone>/tests driver.cpp <clone>/src/llama-kvq-codec.cpp <clone>/src/llama-kvq-pack.cpp -o driver -lpthread

- Compiler: g++ (Ubuntu 15.2.0-4ubuntu4) 15.2.0.
- `-ffp-contract=off` keeps every accumulation in its written order, with no fused multiply-add. This is what makes the digests reproducible by the Rust port.
- Host: AMD Ryzen 9 7900X, Linux 6.17.0-41-generic x86_64. Every call runs with one thread (`n_threads 1`).

## Hashes

| Artifact | SHA-256 |
|---|---|
| `driver.cpp` | `777a75e72f9d1f60762054490cdbfa80bf5dda5a000a7c20f2e628c010857256` |
| `../kvq-codec-goldens.txt` (5,614 bytes) | `c959c8dae99984796d5cc1cdc5feb60e266543d4b2fe98d858274e724a41cbd5` |
| `../kvq-codec-goldens-glibc-2.31.txt` (5,614 bytes) | `6943985730c716cc64cf63cbf1a677cfa00c358715b0fd88138074bf69e76847` |

## Reproduction

On 2026-12-04 the driver was rebuilt from this source with the command above, on the same host and with the same compiler. Its output was byte-identical to the golden file (`cmp`, 5,614 bytes). On 2026-12-05 the same rebuild reproduced it again before the container run below. A different compiler, libc or host can produce different low-order bits. For that reason the Rust test compares the digests only on Linux, takes each fit case's expected arrays from the recorded set that its forward digest reproduces, and compares the error sums at 1e-12.

## Gates image run (glibc 2.35), 2026-12-05

- Image: `nvidia/cuda:12.6.3-devel-ubuntu22.04`, the image the exact-tip gates pin by digest (`sha256:feff5d69da26e2508144318c62441fa292c0131efe91d6ccccaed4e9d1533d9d`).
- Compiler: g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0. libc: `Ubuntu GLIBC 2.35-0ubuntu3.8`.
- Command and reference files: as above, on the same host CPU.
- Output: byte-identical to `../kvq-codec-goldens.txt` (`cmp`, 5,614 bytes, the same SHA-256). The first recorded set therefore covers glibc 2.35 and 2.42, and the test passes in the gates image with it.

## Container run (glibc 2.31), 2026-12-05

- Image: `xavier-cross:cuda122-rust1981`, a local CUDA cross-build image (Rust 1.98.1, CUDA 12.2, Ubuntu 20.04) that some lanes' container suites use. It is not the gates image.
- Compiler: g++ (Ubuntu 9.4.0-1ubuntu1~20.04.2) 9.4.0. libc: `Ubuntu GLIBC 2.31-0ubuntu9.17`.
- Command: the build line above, with the same three reference files at the commit above and the same flags, on the same host CPU (`avx2`, `f16c`, `fma` present).
- Output: `../kvq-codec-goldens-glibc-2.31.txt`, 5,614 bytes, SHA-256 in the table above.

Three lines differ from the glibc 2.42 output, all in `fit_v`:

| Array | glibc 2.42 | glibc 2.31 |
|---|---|---|
| `fwd` | `5890d659d3edebf0` | `e4b9b52817a8c7ab` |
| `inv` | `e2d76889ca0329c5` | `9bb2b40afafdb1aa` |
| `sigma` | `37d657209b756b95` | `8bb7029041868fac` |

The reference calls `std::hypot` twice in its QL iteration (`src/llama-kvq-codec.cpp`, lines 272 and 298) and so does the port. The Rust port's forward digest in this image is `e4b9b52817a8c7ab`, the reference's value here. The bit-allocation digests, which depend on `log2`, are the same on both libms.

## Inputs

No input data is shipped. `make_rows`, `metric_identity` and `metric_spd` draw from the 64-bit LCG `s = s * 6364136223846793005 + 1442695040888963407`, taking the top 24 bits of each step. The same generator is written out in `engine/src/family/kvq_codec.rs`, and the test regenerates every input from it.
