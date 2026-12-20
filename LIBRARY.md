# uam as a library

Besides the `uam` command line tool, this fork builds uam's compiler core as a static library for
programs that compile GLSL to DKSH at run time (a renderer that translates another GPU's shaders,
for example), on the desktop and on the Switch. The library's interface is `uam_api.h`:

```cpp
#include "uam_api.h"

uam::init(true);                       // once, on the compile thread
uam::Result r = uam::compile(uam::Stage::Fragment, glsl);
if (r.ok)
    use(r.dksh);                       // the bytes the uam tool would write to a .dksh file
else
    report(r.log);                     // errors and warnings; the process goes on
uam::shutdown();
```

uam is **not** thread-safe nor reentrant (Mesa's GLSL frontend keeps one static `gl_context`):
call `init()` and every `compile()` on one thread, with a large stack (8 MB on the Switch).

## Building

- **meson** (as the tool): `meson setup build && ninja -C build` builds `libuam.a` next to `uam`;
  `ninja -C build uam_api_test` (`uam_api_test.exe` on Windows) builds the library test.
- **CMake**, without bison, flex or mako: `add_subdirectory(<uam>)` and link `uamlib`, or
  `cmake -S <uam> -B build`. With devkitPro's `Switch.cmake` toolchain it builds for the Switch.
  The tool is the target `uam_tool` on desktop builds, built only on request.
  On Windows it builds with MinGW (`compat/windows.h` gives `strchrnul`; aligned memory comes from
  `_aligned_malloc`).
- **Makefiles**: set `UAM_DIR` and include `sources.mk` (`UAM_SRC`); add `$(UAM_DIR)`,
  `$(UAM_DIR)/source`, `$(UAM_DIR)/mesa-imported`, `$(UAM_DIR)/generated`,
  `$(UAM_DIR)/generated/glsl` and `$(UAM_DIR)/generated/glsl/glcpp` to the include path and define
  `NDEBUG`, as `CMakeLists.txt` does.

CMake and Makefile builds compile the bison, flex and mako outputs committed in `generated/`. After
editing a `.yy`, `.ll`, `.y`, `.l` or `ir_expression_operation.py`, run `tools/generate.sh` from the
repository root (bison, flex, python3 with mako); after a change to a `mesa-imported/*/meson.build`
source list, run `tools/gen_sources_mk.py`.

## Library patches

Changes to the compiler for running inside a program, marked `library patch N` in the sources:

1. **Real mutexes** (`mesa-imported/c11/threads.h`). The header was a single-threaded stub (every lock
   a no-op); it now maps to pthread mutexes. This keeps Mesa's global tables consistent; it does not
   make uam reentrant.
2. **DKSH in memory**: `DekoCompiler::WriteDksh(std::vector<uint8_t>&)` next to `OutputDksh`, the
   same bytes without a file (`source/compiler_iface.*`).
3. **Log callback** (`source/uam_log.h`, `source/mini-os.c`): the frontend's and the compiler
   interface's `fprintf(stderr)`, Mesa's `_mesa_warning` and out-of-memory messages,
   `os_log_message` and nv50_ir's `ERROR()` (a no-op in release builds before) go to
   `uam_set_log_callback` (stderr when unset). `uam::compile` collects them in `Result::log`.
4. **No exit()/abort() from CompileGlsl**: the `exit(1)` in `st_glsl_to_tgsi.cpp`, the `abort()` in
   `lower_mat_op_to_vec.cpp` and `nv50_ir_from_tgsi.cpp`, nv50_ir's `FATAL()` and flex's
   `YY_FATAL_ERROR` (both lexers) call `uam_fatal()`, which logs and `longjmp`s back to
   `DekoCompiler::CompileGlsl`; the compile returns false and what it had allocated is leaked.
   Mesa's `assert`/`unreachable` stay compiled out (`NDEBUG` is always defined for the library).
5. **Resident frontend** (`DekoCompiler::SetFrontendResident`, `uam::init(true)`): Mesa's built-in
   GLSL function library and type tables are built on the first compile and kept, instead of being
   rebuilt and freed around every `DekoCompiler` as the tool does. Same bytes, about 20 % less
   compile time.

The codegen fix a program compiling many shaders in one process needs (`sched` starting at 0x7e0, so
stall counts do not depend on what the heap held) was already in this tree. Maxwell dual issue keeps
its state per program, so it gives the same bytes in one process as the tool.

## Check

`tests/library/api_test.cpp` (`uam_api_test <shader dir> <reference dir>`) compiles every shader of a
directory in one process and compares the bytes with the `.dksh` files the tool wrote, one process a
shader; it also checks that a syntax error fails the compile with the error in its log and that the
next compile works.
