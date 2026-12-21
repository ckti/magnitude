
// ---------------------------------------------------------------------------
// Seismic CUDA device library. Every native CUDA source receives this prelude
// ahead of its generated ABI macros; sources compile under NVRTC with no
// vendor headers. Warp-collective helpers require all 32 lanes of the warp to
// execute them convergently. Global pointers are generic pointers into global
// memory; shared pointers are generic pointers into shared memory.
// ---------------------------------------------------------------------------

// Conversions (same rounding as the compiler's PTX emitter).
__device__ __forceinline__ float seismic_bf16_to_f32(unsigned short value) {
    return __uint_as_float(((unsigned int)value) << 16);
}
__device__ __forceinline__ unsigned short seismic_f32_to_bf16(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short result;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
#else
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    unsigned bias = 0x00007fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
#endif
}
__device__ __forceinline__ float seismic_f16_to_f32(unsigned short value) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
    return result;
}
__device__ __forceinline__ unsigned short seismic_f32_to_f16(float value) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    return result;
}

// Packed pairs: `lo` occupies bits 0..15 (the lower address in memory), `hi`
// bits 16..31. Packing rounds to nearest even.
__device__ __forceinline__ unsigned seismic_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
#else
    return ((unsigned)seismic_f32_to_bf16(hi) << 16) | (unsigned)seismic_f32_to_bf16(lo);
#endif
}
__device__ __forceinline__ unsigned seismic_pack_f16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned result;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(hi), "f"(lo));
    return result;
#else
    return ((unsigned)seismic_f32_to_f16(hi) << 16) | (unsigned)seismic_f32_to_f16(lo);
#endif
}
__device__ __forceinline__ float2 seismic_unpack_bf16x2(unsigned pair) {
    return make_float2(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
}
__device__ __forceinline__ float2 seismic_unpack_f16x2(unsigned pair) {
    float lo, hi;
    asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.f32.f16 %0, l;\n\tcvt.f32.f16 %1, h;\n\t}"
        : "=f"(lo), "=f"(hi)
        : "r"(pair));
    return make_float2(lo, hi);
}

// Explicitly rounded arithmetic. Formation runs with `--fmad=false`, so a
// fused multiply-add happens only where a kernel writes `seismic_fma_rn`.
__device__ __forceinline__ float seismic_fma_rn(float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}
__device__ __forceinline__ float seismic_mul_rn(float a, float b) {
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}
__device__ __forceinline__ float seismic_add_rn(float a, float b) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// Hardware approximations (MUFU). Not correctly rounded: admitted only where
// an entry's precision gate allows them. Subnormals are preserved.
__device__ __forceinline__ float seismic_ex2_approx(float x) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_lg2_approx(float x) {
    float result;
    asm("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_rcp_approx(float x) {
    float result;
    asm("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_rsqrt_approx(float x) {
    float result;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ float seismic_tanh_approx(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float result;
    asm("tanh.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
#else
    return tanhf(x);
#endif
}

// Address spaces and lane id.
__device__ __forceinline__ unsigned seismic_lane_id() {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}
__device__ __forceinline__ unsigned seismic_shared_address(const void* shared) {
    unsigned long long address;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(shared));
    return (unsigned)address;
}
__device__ __forceinline__ const void* seismic_from_shared_address(unsigned address) {
    unsigned long long ptr;
    asm("cvta.shared.u64 %0, %1;" : "=l"(ptr) : "l"((unsigned long long)address));
    return (const void*)ptr;
}

// Non-coherent (read-only path) global loads. The memory must not be written
// while the kernel runs. `_na` does not allocate in L1 (streamed data).
__device__ __forceinline__ unsigned seismic_ld_nc_u32(const void* global) {
    unsigned value;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(global));
    return value;
}
__device__ __forceinline__ uint2 seismic_ld_nc_v2(const void* global) {
    uint2 value;
    asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(global));
    return value;
}
__device__ __forceinline__ uint4 seismic_ld_nc_v4(const void* global) {
    uint4 value;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(global));
    return value;
}
__device__ __forceinline__ unsigned seismic_ld_nc_na_u32(const void* global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned value;
    asm("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(value) : "l"(global));
    return value;
#else
    return seismic_ld_nc_u32(global);
#endif
}
__device__ __forceinline__ uint2 seismic_ld_nc_na_v2(const void* global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 value;
    asm("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];" : "=r"(value.x), "=r"(value.y) : "l"(global));
    return value;
#else
    return seismic_ld_nc_v2(global);
#endif
}
__device__ __forceinline__ uint4 seismic_ld_nc_na_v4(const void* global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 value;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(global));
    return value;
#else
    return seismic_ld_nc_v4(global);
#endif
}

// Prefetch the line holding `global` into L2.
__device__ __forceinline__ void seismic_prefetch_l2(const void* global) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(global));
}

// Programmatic dependent launch (sm_90 and later). In a replayed submission,
// a launch of a module that declares SEISMIC_PROGRAMMATIC_DEPENDENCY may start
// while the launch before it is still running. Before `seismic_dependency_wait`
// returns it may read only weights (which no launch of a submission writes)
// and what launches before its predecessor wrote, and may write nothing; the
// call returns once its predecessor has completed with its writes visible.
// A declaring module calls it unconditionally in every block of every one of
// its kernels, typically after issuing its first weight loads, which then
// overlap the predecessor's tail. Without a programmatic predecessor (another
// module, a launch-by-launch submission, an older device) it returns at once.
//
// `seismic_dependents_launch` lets the next launch start once every block of
// this launch has called it (or exited). A kernel calls it only after its own
// wait, so at most two launches run at once and a launch's predecessor's
// predecessor has always completed when it starts.
__device__ __forceinline__ void seismic_dependency_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void seismic_dependents_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// Both, for a kernel with nothing to issue before its wait.
__device__ __forceinline__ void seismic_dependency_start() {
    seismic_dependency_wait();
    seismic_dependents_launch();
}
// The module-level declaration the loader reads (`cuModuleGetGlobal`).
#if __CUDA_ARCH__ >= 900
#define SEISMIC_PROGRAMMATIC_DEPENDENCY extern "C" __device__ unsigned seismic_programmatic_dependency = 1u;
#else
#define SEISMIC_PROGRAMMATIC_DEPENDENCY
#endif

// Asynchronous 16-byte global-to-shared copies (L2 only, bypassing L1). Both
// addresses are 16-byte aligned. `_zfill` copies `source_bytes` (0..16) bytes
// and writes zeros for the rest; `global` must still be a valid address.
// A copy is complete for the issuing thread after the wait that retires its
// group; other threads observe it only after a following barrier.
__device__ __forceinline__ void seismic_cp_async_16(void* shared, const void* global) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 ::"r"(seismic_shared_address(shared)), "l"(global)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(shared) = *reinterpret_cast<const uint4*>(global);
#endif
}
__device__ __forceinline__ void seismic_cp_async_16_zfill(void* shared, const void* global,
                                                          unsigned source_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 ::"r"(seismic_shared_address(shared)), "l"(global), "r"(source_bytes)
                 : "memory");
#else
    if (source_bytes >= 16u) {
        *reinterpret_cast<uint4*>(shared) = *reinterpret_cast<const uint4*>(global);
    } else if (source_bytes == 0u) {
        *reinterpret_cast<uint4*>(shared) = make_uint4(0u, 0u, 0u, 0u);
    } else {
        unsigned char* dst = reinterpret_cast<unsigned char*>(shared);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(global);
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            dst[i] = i < source_bytes ? src[i] : (unsigned char)0;
        }
    }
#endif
}
__device__ __forceinline__ void seismic_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
// Wait until at most `PENDING` committed groups are still in flight.
template <int PENDING>
__device__ __forceinline__ void seismic_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
#endif
}
__device__ __forceinline__ void seismic_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

// Warp shuffles over the full warp. Out-of-range `up`/`down` sources return
// the caller's own value.
__device__ __forceinline__ unsigned seismic_shfl_xor_u32(unsigned value, unsigned lane_mask) {
    unsigned result;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(lane_mask));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_idx_u32(unsigned value, unsigned source_lane) {
    unsigned result;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(source_lane));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_down_u32(unsigned value, unsigned delta) {
    unsigned result;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(delta));
    return result;
}
__device__ __forceinline__ unsigned seismic_shfl_up_u32(unsigned value, unsigned delta) {
    unsigned result;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;"
                 : "=r"(result) : "r"(value), "r"(delta));
    return result;
}
__device__ __forceinline__ float seismic_shfl_xor_f32(float value, unsigned lane_mask) {
    return __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(value), lane_mask));
}
__device__ __forceinline__ float seismic_shfl_idx_f32(float value, unsigned source_lane) {
    return __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(value), source_lane));
}
__device__ __forceinline__ float seismic_shfl_down_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_down_u32(__float_as_uint(value), delta));
}
__device__ __forceinline__ float seismic_shfl_up_f32(float value, unsigned delta) {
    return __uint_as_float(seismic_shfl_up_u32(__float_as_uint(value), delta));
}

// Butterfly reductions: every lane receives the result, combined in the fixed
// order xor 16, 8, 4, 2, 1 (bitwise identical on every lane and every run).
__device__ __forceinline__ float seismic_warp_sum_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = seismic_add_rn(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}
__device__ __forceinline__ float seismic_warp_max_f32(float value) {
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value = fmaxf(value, seismic_shfl_xor_f32(value, mask));
    }
    return value;
}

// Integer warp reductions in one instruction (sm_80+); warp shuffle butterfly below.
__device__ __forceinline__ unsigned seismic_redux_add_u32(unsigned value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned result;
    asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
#pragma unroll
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        value += seismic_shfl_xor_u32(value, mask);
    }
    return value;
#endif
}
__device__ __forceinline__ unsigned seismic_redux_min_u32(unsigned value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned result;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
#pragma unroll
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        unsigned other = seismic_shfl_xor_u32(value, mask);
        if (other < value) value = other;
    }
    return value;
#endif
}
__device__ __forceinline__ unsigned seismic_redux_max_u32(unsigned value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned result;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
#pragma unroll
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        unsigned other = seismic_shfl_xor_u32(value, mask);
        if (other > value) value = other;
    }
    return value;
#endif
}
__device__ __forceinline__ int seismic_redux_add_s32(int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int result;
    asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
    return (int)seismic_redux_add_u32((unsigned)value);
#endif
}
__device__ __forceinline__ int seismic_redux_min_s32(int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int result;
    asm volatile("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
#pragma unroll
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        int other = (int)seismic_shfl_xor_u32((unsigned)value, mask);
        if (other < value) value = other;
    }
    return value;
#endif
}
__device__ __forceinline__ int seismic_redux_max_s32(int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int result;
    asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(result) : "r"(value));
    return result;
#else
#pragma unroll
    for (unsigned mask = 16; mask > 0; mask >>= 1) {
        int other = (int)seismic_shfl_xor_u32((unsigned)value, mask);
        if (other > value) value = other;
    }
    return value;
#endif
}

// Four-way byte dot products accumulated into `acc`: bytes of `a` and `b` in
// little-endian order, signed (s8) or unsigned (u8).
__device__ __forceinline__ int seismic_dp4a_s8(int a, int b, int acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int result;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
#else
    const int a0 = (signed char)(a & 0xff);
    const int a1 = (signed char)((a >> 8) & 0xff);
    const int a2 = (signed char)((a >> 16) & 0xff);
    const int a3 = (signed char)((a >> 24) & 0xff);
    const int b0 = (signed char)(b & 0xff);
    const int b1 = (signed char)((b >> 8) & 0xff);
    const int b2 = (signed char)((b >> 16) & 0xff);
    const int b3 = (signed char)((b >> 24) & 0xff);
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}
__device__ __forceinline__ int seismic_dp4a_u8s8(unsigned a, int b, int acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int result;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(acc));
    return result;
#else
    const int a0 = (int)(a & 0xffu);
    const int a1 = (int)((a >> 8) & 0xffu);
    const int a2 = (int)((a >> 16) & 0xffu);
    const int a3 = (int)((a >> 24) & 0xffu);
    const int b0 = (signed char)(b & 0xff);
    const int b1 = (signed char)((b >> 8) & 0xff);
    const int b2 = (signed char)((b >> 16) & 0xff);
    const int b3 = (signed char)((b >> 24) & 0xff);
    return acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// ldmatrix: 8x8 matrices of 16-bit elements from shared memory. Lane
// 8*i + r supplies the 16-byte-aligned address of row r of matrix i (lanes
// 0..7 for x1, 0..15 for x2, all for x4). Register i of lane l receives, from
// matrix i, row l/4, columns 2*(l%4) and 2*(l%4)+1 (low half first); with
// `_trans`, column l/4, rows 2*(l%4) and 2*(l%4)+1.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750
template <int N>
__device__ __forceinline__ void seismic_ldmatrix_emu(unsigned (&fragment)[N], const void* shared) {
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned saddr = seismic_shared_address(shared);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const unsigned row_addr = seismic_shfl_idx_u32(saddr, (unsigned)(8 * i) + g);
        const unsigned* ptr = reinterpret_cast<const unsigned*>(seismic_from_shared_address(row_addr));
        fragment[i] = ptr[t];
    }
}
template <int N>
__device__ __forceinline__ void seismic_ldmatrix_trans_emu(unsigned (&fragment)[N], const void* shared) {
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned saddr = seismic_shared_address(shared);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const unsigned row0_addr = seismic_shfl_idx_u32(saddr, (unsigned)(8 * i) + (t << 1));
        const unsigned row1_addr = seismic_shfl_idx_u32(saddr, (unsigned)(8 * i) + (t << 1) + 1u);
        const unsigned short* p0 = reinterpret_cast<const unsigned short*>(seismic_from_shared_address(row0_addr));
        const unsigned short* p1 = reinterpret_cast<const unsigned short*>(seismic_from_shared_address(row1_addr));
        fragment[i] = ((unsigned)p1[g] << 16) | (unsigned)p0[g];
    }
}
#endif

__device__ __forceinline__ void seismic_ldmatrix_x1(unsigned (&fragment)[1], const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                 : "=r"(fragment[0])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_emu<1>(fragment, shared);
#endif
}
__device__ __forceinline__ void seismic_ldmatrix_x2(unsigned (&fragment)[2], const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_emu<2>(fragment, shared);
#endif
}
__device__ __forceinline__ void seismic_ldmatrix_x4(unsigned (&fragment)[4], const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_emu<4>(fragment, shared);
#endif
}
__device__ __forceinline__ void seismic_ldmatrix_x1_trans(unsigned (&fragment)[1],
                                                          const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];"
                 : "=r"(fragment[0])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_trans_emu<1>(fragment, shared);
#endif
}
__device__ __forceinline__ void seismic_ldmatrix_x2_trans(unsigned (&fragment)[2],
                                                          const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(fragment[0]), "=r"(fragment[1])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_trans_emu<2>(fragment, shared);
#endif
}
__device__ __forceinline__ void seismic_ldmatrix_x4_trans(unsigned (&fragment)[4],
                                                          const void* shared) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(seismic_shared_address(shared)));
#else
    seismic_ldmatrix_trans_emu<4>(fragment, shared);
#endif
}

// Warp-level tensor-core MMA, acc += A * B, with lane l = 4g + t (g = l/4,
// t = l%4). Accumulator (16x8 f32 or s32): acc[0], acc[1] = row g, columns
// 2t, 2t+1; acc[2], acc[3] = row g+8, same columns.
//
// m16n8k16, 16-bit elements (f16 or bf16), each register a packed pair with
// the lower k in the low half:
//   A (16x16, row-major): a[0] = row g, k 2t..2t+1; a[1] = row g+8, k 2t..2t+1;
//                         a[2] = row g, k 2t+8..2t+9; a[3] = row g+8, k 2t+8..2t+9.
//   B (16x8, k by n):     b[0] = column g, k 2t..2t+1; b[1] = column g, k 2t+8..2t+9.
//
// m16n8k32, signed 8-bit elements, four per register with the lowest k in the
// lowest byte:
//   A (16x32): a[0] = row g, k 4t..4t+3; a[1] = row g+8, k 4t..4t+3;
//              a[2] = row g, k 4t+16..4t+19; a[3] = row g+8, k 4t+16..4t+19.
//   B (32x8):  b[0] = column g, k 4t..4t+3; b[1] = column g, k 4t+16..4t+19.
__device__ __forceinline__ void seismic_mma_m16n8k16_f16(float (&acc)[4], const unsigned (&a)[4],
                                                         const unsigned (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned a_base = g << 2;
    const unsigned b0_base = t << 3;
    const unsigned b1_base = b0_base + 4u;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const float2 a0 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[0], a_base + s));
        const float2 a1 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[1], a_base + s));
        const float2 a2 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[2], a_base + s));
        const float2 a3 = seismic_unpack_f16x2(seismic_shfl_idx_u32(a[3], a_base + s));
        const float2 b0_lo = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[0], b0_base + s));
        const float2 b0_hi = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[1], b0_base + s));
        const float2 b1_lo = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[0], b1_base + s));
        const float2 b1_hi = seismic_unpack_f16x2(seismic_shfl_idx_u32(b[1], b1_base + s));
        acc[0] = seismic_fma_rn(a0.x, b0_lo.x, acc[0]);
        acc[0] = seismic_fma_rn(a0.y, b0_lo.y, acc[0]);
        acc[0] = seismic_fma_rn(a2.x, b0_hi.x, acc[0]);
        acc[0] = seismic_fma_rn(a2.y, b0_hi.y, acc[0]);
        acc[1] = seismic_fma_rn(a0.x, b1_lo.x, acc[1]);
        acc[1] = seismic_fma_rn(a0.y, b1_lo.y, acc[1]);
        acc[1] = seismic_fma_rn(a2.x, b1_hi.x, acc[1]);
        acc[1] = seismic_fma_rn(a2.y, b1_hi.y, acc[1]);
        acc[2] = seismic_fma_rn(a1.x, b0_lo.x, acc[2]);
        acc[2] = seismic_fma_rn(a1.y, b0_lo.y, acc[2]);
        acc[2] = seismic_fma_rn(a3.x, b0_hi.x, acc[2]);
        acc[2] = seismic_fma_rn(a3.y, b0_hi.y, acc[2]);
        acc[3] = seismic_fma_rn(a1.x, b1_lo.x, acc[3]);
        acc[3] = seismic_fma_rn(a1.y, b1_lo.y, acc[3]);
        acc[3] = seismic_fma_rn(a3.x, b1_hi.x, acc[3]);
        acc[3] = seismic_fma_rn(a3.y, b1_hi.y, acc[3]);
    }
#endif
}
// m16n8k16 F16 MMA with F16 accumulator: acc[0] = packed f16x2 {row g, cols 2t..2t+1},
// acc[1] = packed f16x2 {row g+8, cols 2t..2t+1}.
__device__ __forceinline__ void seismic_mma_m16n8k16_f16_acc16(unsigned (&acc)[2],
                                                               const unsigned (&a)[4],
                                                               const unsigned (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, "
        "{%6, %7}, {%0, %1};"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    const float2 c0 = seismic_unpack_f16x2(acc[0]);
    const float2 c1 = seismic_unpack_f16x2(acc[1]);
    float f[4] = {c0.x, c0.y, c1.x, c1.y};
    seismic_mma_m16n8k16_f16(f, a, b);
    acc[0] = seismic_pack_f16x2(f[0], f[1]);
    acc[1] = seismic_pack_f16x2(f[2], f[3]);
#endif
}
__device__ __forceinline__ void seismic_mma_m16n8k16_bf16(float (&acc)[4], const unsigned (&a)[4],
                                                          const unsigned (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned a_base = g << 2;
    const unsigned b0_base = t << 3;
    const unsigned b1_base = b0_base + 4u;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const float2 a0 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[0], a_base + s));
        const float2 a1 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[1], a_base + s));
        const float2 a2 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[2], a_base + s));
        const float2 a3 = seismic_unpack_bf16x2(seismic_shfl_idx_u32(a[3], a_base + s));
        const float2 b0_lo = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[0], b0_base + s));
        const float2 b0_hi = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[1], b0_base + s));
        const float2 b1_lo = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[0], b1_base + s));
        const float2 b1_hi = seismic_unpack_bf16x2(seismic_shfl_idx_u32(b[1], b1_base + s));
        acc[0] = seismic_fma_rn(a0.x, b0_lo.x, acc[0]);
        acc[0] = seismic_fma_rn(a0.y, b0_lo.y, acc[0]);
        acc[0] = seismic_fma_rn(a2.x, b0_hi.x, acc[0]);
        acc[0] = seismic_fma_rn(a2.y, b0_hi.y, acc[0]);
        acc[1] = seismic_fma_rn(a0.x, b1_lo.x, acc[1]);
        acc[1] = seismic_fma_rn(a0.y, b1_lo.y, acc[1]);
        acc[1] = seismic_fma_rn(a2.x, b1_hi.x, acc[1]);
        acc[1] = seismic_fma_rn(a2.y, b1_hi.y, acc[1]);
        acc[2] = seismic_fma_rn(a1.x, b0_lo.x, acc[2]);
        acc[2] = seismic_fma_rn(a1.y, b0_lo.y, acc[2]);
        acc[2] = seismic_fma_rn(a3.x, b0_hi.x, acc[2]);
        acc[2] = seismic_fma_rn(a3.y, b0_hi.y, acc[2]);
        acc[3] = seismic_fma_rn(a1.x, b1_lo.x, acc[3]);
        acc[3] = seismic_fma_rn(a1.y, b1_lo.y, acc[3]);
        acc[3] = seismic_fma_rn(a3.x, b1_hi.x, acc[3]);
        acc[3] = seismic_fma_rn(a3.y, b1_hi.y, acc[3]);
    }
#endif
}
__device__ __forceinline__ void seismic_mma_m16n8k32_s8(int (&acc)[4], const unsigned (&a)[4],
                                                        const unsigned (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
        "{%8, %9}, {%0, %1, %2, %3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned a_base = g << 2;
    const unsigned b0_base = t << 3;
    const unsigned b1_base = b0_base + 4u;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const int a0 = (int)seismic_shfl_idx_u32(a[0], a_base + s);
        const int a1 = (int)seismic_shfl_idx_u32(a[1], a_base + s);
        const int a2 = (int)seismic_shfl_idx_u32(a[2], a_base + s);
        const int a3 = (int)seismic_shfl_idx_u32(a[3], a_base + s);
        const int b0_lo = (int)seismic_shfl_idx_u32(b[0], b0_base + s);
        const int b0_hi = (int)seismic_shfl_idx_u32(b[1], b0_base + s);
        const int b1_lo = (int)seismic_shfl_idx_u32(b[0], b1_base + s);
        const int b1_hi = (int)seismic_shfl_idx_u32(b[1], b1_base + s);
        acc[0] = seismic_dp4a_s8(a2, b0_hi, seismic_dp4a_s8(a0, b0_lo, acc[0]));
        acc[1] = seismic_dp4a_s8(a2, b1_hi, seismic_dp4a_s8(a0, b1_lo, acc[1]));
        acc[2] = seismic_dp4a_s8(a3, b0_hi, seismic_dp4a_s8(a1, b0_lo, acc[2]));
        acc[3] = seismic_dp4a_s8(a3, b1_hi, seismic_dp4a_s8(a1, b1_lo, acc[3]));
    }
#endif
}
// m16n8k16, signed 8-bit elements: one k16 half of the m16n8k32 operands
// above, a = {a[0], a[1]} (or {a[2], a[3]}) and b = b[0] (or b[1]).
__device__ __forceinline__ void seismic_mma_m16n8k16_s8(int (&acc)[4], unsigned a0, unsigned a1, unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    const unsigned lane = seismic_lane_id();
    const unsigned g = lane >> 2;
    const unsigned t = lane & 3u;
    const unsigned a_base = g << 2;
    const unsigned b0_base = t << 3;
    const unsigned b1_base = b0_base + 4u;
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        const int ra0 = (int)seismic_shfl_idx_u32(a0, a_base + s);
        const int ra1 = (int)seismic_shfl_idx_u32(a1, a_base + s);
        const int rb0 = (int)seismic_shfl_idx_u32(b, b0_base + s);
        const int rb1 = (int)seismic_shfl_idx_u32(b, b1_base + s);
        acc[0] = seismic_dp4a_s8(ra0, rb0, acc[0]);
        acc[1] = seismic_dp4a_s8(ra0, rb1, acc[1]);
        acc[2] = seismic_dp4a_s8(ra1, rb0, acc[2]);
        acc[3] = seismic_dp4a_s8(ra1, rb1, acc[3]);
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
// Volta+ warp-match and sleep intrinsics emulated for Kepler/Maxwell/Pascal.
template <typename T>
__device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, T value) {
    unsigned int peers = 0u;
    unsigned int remaining = mask;
    while (remaining != 0u) {
        const int leader = __ffs(remaining) - 1;
        const T leader_val = __shfl_sync(mask, value, leader);
        const unsigned int same = __ballot_sync(mask, value == leader_val);
        if (value == leader_val) {
            peers = same;
        }
        remaining &= ~same;
    }
    return peers;
}

__device__ __forceinline__ void __nanosleep(unsigned int ns) {
    const unsigned long long start = clock64();
    while (clock64() - start < (unsigned long long)ns) {
    }
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// Ampere+ warp reduction intrinsic emulated via warp shuffles on pre-sm_80.
__device__ __forceinline__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int value) {
    unsigned int sum = 0u;
    unsigned int remaining = mask;
    while (remaining != 0u) {
        const int lane = __ffs(remaining) - 1;
        sum += __shfl_sync(mask, value, lane);
        remaining &= remaining - 1u;
    }
    return sum;
}

__device__ __forceinline__ int __reduce_add_sync(unsigned int mask, int value) {
    return (int)__reduce_add_sync(mask, (unsigned int)value);
}
#endif
