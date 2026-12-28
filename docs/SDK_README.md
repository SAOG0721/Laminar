# Project Laminar SDK v0.5.0 (Windows x64)

Ready-to-use C-ABI SDK for **Project Laminar v0.5.0** — cross-vendor, pure **Direct3D 11 SM 5.0 (`cs_5_0`)** real-time optical flow (MPL-2.0).

## Package Layout

- `bin/laminar.dll` — Windows x64 C-ABI DLL (**19 embedded `cs_5_0` compute shaders**, static `/MT` CRT — no FXC, no `.cso` files, and no MSVC runtime DLLs required)
- `lib/laminar.lib` — MSVC import library for `laminar.dll`
- `include/laminar/laminar_c.h` — Self-contained pure C/C++ ABI header (`LAMINAR_ABI_VERSION = 1`)
- `lib/cmake/Laminar/` — Relocatable CMake config exporting `Laminar::laminar`
- `examples/minimal_d3d11/` — Standalone D3D11 verification example (uses only this SDK folder)
- `LICENSE` — Mozilla Public License 2.0 (MPL-2.0)

## Quick Start (CMake)

```powershell
# From a VS 2022 x64 Developer Command Prompt:
cmake -S examples/minimal_d3d11 -B build_example -G Ninja -DCMAKE_PREFIX_PATH="$PWD"
cmake --build build_example
.\build_example\minimal_d3d11.exe
```

In your own `CMakeLists.txt`:

```cmake
find_package(Laminar 0.5.0 REQUIRED)
target_link_libraries(your_app PRIVATE Laminar::laminar)
# Copy laminar.dll next to your executable:
add_custom_command(TARGET your_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:Laminar::laminar>"
        "$<TARGET_FILE_DIR:your_app>")
```

## C / Non-CMake Integration (C++, Rust, C#, Zig)

- Include `include/laminar/laminar_c.h`, link `lib/laminar.lib`, and deploy `bin/laminar.dll` alongside your executable (or load `laminar.dll` dynamically via `LoadLibrary` / `libloading` / P/Invoke).
- Set `struct_size` on `laminar_config` (or call `laminar_default_config(&cfg)`) and on `laminar_frame_input`.
- **Flow contract**: `flow_backward_texture` (`DXGI_FORMAT_R16G16_FLOAT`, full resolution) stores `CurrentToPrevious` in `SourcePixels` (`+X` right, `+Y` down), `Curr(x, y) ≈ Prev(x + mv.x, y + mv.y)`. Do not call `Release()` on borrowed pointers returned in `laminar_motion_packet`.
- **Confidence contract**: Laminar emits no external `AuxMask` texture; downstream consumers needing one clear a caller-owned `R8_UNORM` RTV to `1.0` on valid frames and `0.0` on first/reset frames.
- **Note**: This prebuilt DLL SDK exposes the stable pure C ABI (`laminar/laminar_c.h`). For the original C++ static library interface (`laminar_engine.h`), build from source or see `Laminar-v0.5.0-win-x64.zip`.

---

## 简体中文快速上手

开箱即用的 **Project Laminar v0.5.0** Windows x64 C-ABI 预编译 SDK，内置全部 **19 个已编译 SM 5.0 (`cs_5_0`) 计算着色器**并采用静态 CRT（`/MT`），下游无需安装 FXC、无需部署 `.cso` 文件、无需匹配 MSVC CRT/STL ABI 版本，可直接被 C / C++ / Rust / C# / Zig 接入。

```powershell
# 在 VS 2022 x64 开发者命令行下直接编译并运行最小示例：
cmake -S examples/minimal_d3d11 -B build_example -G Ninja -DCMAKE_PREFIX_PATH="$PWD"
cmake --build build_example
.\build_example\minimal_d3d11.exe
```

- **CMake 接入**：传入 `-DCMAKE_PREFIX_PATH=<解压后的SDK目录>`，`find_package(Laminar 0.5.0 REQUIRED)` 后链接 `Laminar::laminar`，并在 `POST_BUILD` 中拷贝 `$<TARGET_FILE:Laminar::laminar>`（`laminar.dll`）至可执行文件目录。
- **直接/FFI 接入**：包含 `include/laminar/laminar_c.h`、链接 `lib/laminar.lib`、随程序分发 `bin/laminar.dll`（或直接动态加载 `laminar.dll`）。
- **输出语义与生命周期**：`flow_backward_texture`（`R16G16_FLOAT`，全分辨率）为 `CurrentToPrevious`（`SourcePixels`，向右 `+5 px` 对应 `mv.x ≈ -5.0`）；`laminar_motion_packet` 中返回的 D3D11 接口指针由引擎持有，**请勿**调用 `Release()`。
- **说明**：本预编译 DLL SDK 仅暴露稳定纯 C ABI（`laminar/laminar_c.h`）；原 C++ 静态库接口（`laminar_engine.h`）请从源码构建或参阅 `Laminar-v0.5.0-win-x64.zip`。
