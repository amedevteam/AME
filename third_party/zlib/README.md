> Upstream: https://github.com/cloudflare/zlib, branch `gcc.amd64`, revision
> `3944b7d59cf50aa144d8bba69809edea072161d4` (committed 2026-02-25; the branch head when the branch archive
> `https://github.com/cloudflare/zlib/archive/refs/heads/gcc.amd64.zip` was downloaded on 2026-11-28, SHA-256
> `7ed021d9b4a93a849fae2f17788837def17db4bbe4b6bd27e54ea306b001d81f`). Based on zlib 1.2.8.
>
> Removed only `doc/`, `examples/`, `test/` (the CMake build adds it only with `BUILD_EXAMPLES`), `zlib.3.pdf` and the
> CI configuration (`.github/`). The rest of the tree is as upstream ships it. No upstream file is modified. To update:
> download the branch again, copy it without those paths, and update the revision and hash here.

# Cloudflare fork of Zlib

This is a fork of zlib with performance improvements developed for use at Cloudflare.

## Deprecated

We're avoiding use of memory-unsafe languages, and don't plan any further development of this library.

We recommend switching to [zlib-rs](https://lib.rs/crates/zlib-rs) instead.
