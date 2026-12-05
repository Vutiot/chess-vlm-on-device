#!/bin/bash
# Android arm64 binaries with the Image2FEN Mali kernels (outside git): llama.cpp 5f83714 + one-pass patch +
# patches/llama.cpp-5f83714-vk-profiling.patch + the kernel patches of patches/ (llama.cpp-5f83714-mali-*.patch),
# in a separate worktree (default ~/llama.cpp-mali; ~/llama.cpp-onepass and ~/llama.cpp-vkprof are not modified):
#   git -C ~/llama.cpp-onepass worktree add --detach ~/llama.cpp-mali cbdc86b
#   for p in <repo>/patches/llama.cpp-5f83714-vk-profiling.patch <repo>/patches/llama.cpp-5f83714-mali-*.patch; do
#     git -C ~/llama.cpp-mali apply $p; done
# Outputs stripped/{llama-server,llama-mtmd-cli,test-backend-ops}-vulkan-mali. The CPU build is unchanged (bin/prof/test-backend-ops-cpu).
set -e
SRC=${SRC:-$HOME/llama.cpp-mali}; cd "$SRC"
CM=$HOME/venvs/image2fen/bin/cmake; NDK=$HOME/android-ndk/android-ndk-r27c; VKH=$HOME/vulkan-headers-1.3.275/include
COMMON=(-G "Unix Makefiles" -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF
        -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16 -DLLAMA_BUILD_TESTS=ON)
$CM -S . -B build-android-vulkan "${COMMON[@]}" -DANDROID_PLATFORM=android-33 -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=$NDK/shader-tools/linux-x86_64/glslc -DVulkan_INCLUDE_DIR=$VKH \
  -DSPIRV-Headers_DIR=$HOME/spirv-headers-ndk-cmake -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH \
  -DCMAKE_CXX_FLAGS="-I$VKH" -DCMAKE_C_FLAGS="-I$VKH" > /dev/null
nice -n 19 $CM --build build-android-vulkan -j${JOBS:-2} --target llama-server llama-mtmd-cli test-backend-ops
mkdir -p stripped; S=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip
for b in llama-server llama-mtmd-cli test-backend-ops; do $S -o stripped/$b-vulkan-mali build-android-vulkan/bin/$b; done
ls -la stripped; sha256sum stripped/*; echo MALI_BUILD_DONE
