#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed; tests/backend.rs checks that it is up to date).
#
# Pinned toolchain: shaderc v2026.4 with its pinned glslang 16.6.0
# (e1b562a8bed273a02f30b59b66a5d499793cede5) and spirv-tools v2026.4
# (ef96ed763b43b59b33b31b362f09a02b729fa1c9), as in Vulkan SDK 1.4.363.0
# glslc (verified with a source build of tag v2026.4 using MSVC).  The committed
# SPIR-V is byte-for-byte reproducible with that toolchain; distro packages such
# as MSYS2 pair shaderc with other glslang/spirv-tools revisions and emit
# different declaration/SPIR-V Id ordering.  Override the executable with
# STRATA_GLSC=/path/to/glslc.
set -e
glslc=${STRATA_GLSC:-glslc}
ver=$("$glslc" --version 2>&1 || true)
case "$ver" in
    *2026.4*) ;;
    *) echo "warning: tools/gen_spirv.sh expects MSVC-built shaderc 2026.4 (Vulkan SDK 1.4.363.0); got: $(printf '%s\n' "$ver" | head -n 1)" >&2 ;;
esac
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
for f in *.comp; do "$glslc" --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"; done
# The kernels that use `double` again without it (`-DNO_FP64`, see common.glsl), for devices without shaderFloat64.
for n in attn_merge ink_clip kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done
