#!/bin/bash
# Android arm64 binaries for the phase-0 measurements (outside git): llama.cpp 5f83714 + the one-pass patch
# (same source as the phone runs) + patches/llama.cpp-5f83714-vk-profiling.patch, which only
#  - removes a debug assert that aborts every run with GGML_VK_PERF_LOGGER=1 at this commit,
#  - prints the "ggml_vulkan: N = <device> | fp16 | int dot | matrix cores ..." line at INFO level,
#  - adds the Image2FEN shapes to test-backend-ops perf (I2F_PERF_SHAPES=1).
# The tree is a separate git worktree (default ~/llama.cpp-vkprof), ~/llama.cpp-onepass is not modified:
#   git -C ~/llama.cpp-onepass worktree add --detach ~/llama.cpp-vkprof cbdc86b
#   git -C ~/llama.cpp-vkprof apply <repo>/patches/llama.cpp-5f83714-vk-profiling.patch
set -e
SRC=${SRC:-$HOME/llama.cpp-vkprof}; cd "$SRC"
CM=$HOME/venvs/image2fen/bin/cmake; NDK=$HOME/android-ndk/android-ndk-r27c; VKH=$HOME/vulkan-headers-1.3.275/include
COMMON=(-G "Unix Makefiles" -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF
        -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16 -DLLAMA_BUILD_TESTS=ON)
$CM -S . -B build-android "${COMMON[@]}" -DANDROID_PLATFORM=android-28 > /dev/null
nice -n 19 $CM --build build-android -j${JOBS:-2} --target test-backend-ops
$CM -S . -B build-android-vulkan "${COMMON[@]}" -DANDROID_PLATFORM=android-33 -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=$NDK/shader-tools/linux-x86_64/glslc -DVulkan_INCLUDE_DIR=$VKH \
  -DSPIRV-Headers_DIR=$HOME/spirv-headers-ndk-cmake -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DCMAKE_CXX_FLAGS="-I$VKH" -DCMAKE_C_FLAGS="-I$VKH" > /dev/null
nice -n 19 $CM --build build-android-vulkan -j${JOBS:-2} --target llama-server llama-mtmd-cli test-backend-ops
mkdir -p stripped; S=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip
$S -o stripped/test-backend-ops-cpu build-android/bin/test-backend-ops
for b in llama-server llama-mtmd-cli test-backend-ops; do $S -o stripped/$b-vulkan-prof build-android-vulkan/bin/$b; done
ls -la stripped; sha256sum stripped/*; echo VKPROF_BUILD_DONE
