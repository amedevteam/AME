> Upstream: https://github.com/libsdl-org/SDL/releases/download/release-3.4.20/SDL3-3.4.20.tar.gz (SDL 3.4.20,
> revision `f00dc919ca35b9756316e86c4777392de442f9b2`), SHA-256
> `f3bb06f55bed9557227a700af2ea62e49497ebdf58037732a731a5fb3ef8581f`, matching the GitHub release asset digest.
>
> Removed only `docs/`, `examples/`, `test/`, `src/test/` (the SDL3_test library, built only with `SDL_TEST_LIBRARY`),
> the IDE and other build-system projects (`VisualC/`, `VisualC-GDK/`, `Xcode/`, `android-project/`, `Android.mk`)
> and upstream's coding-agent instructions (`AGENTS.md`, `CLAUDE.md`, which agents working in this repository would
> otherwise load). The rest of the tree, every platform backend, `src/hidapi/` and `cmake/` included, is as upstream
> ships it; SDL's CMake options select what is compiled. No upstream file is modified. To update: extract a new
> release, copy it without those paths, and update the version, revision and hash here.

Simple DirectMedia Layer (SDL for short) is a cross-platform library
designed to make it easy to write multi-media software, such as games
and emulators.

You can find the latest release and additional information at:
https://www.libsdl.org/

Installation instructions and a quick introduction is available in
[INSTALL.md](INSTALL.md)

This library is distributed under the terms of the zlib license,
available in [LICENSE.txt](LICENSE.txt).

Enjoy!

Sam Lantinga (slouken@libsdl.org)
