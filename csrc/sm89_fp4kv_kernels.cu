#include "sm89_fp4kv.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sm89_fp4kv {

// -----------------------------------------------------------------------------
// Device Primitives: E2M1 <-> E4M3, Shifted-LUT PRMT, cp.async & Walsh-Hadamard
// -----------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(raw, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ void unpack4_e4m3_to_f32(
    uint32_t packed4,
    float& f0, float& f1, float& f2, float& f3) {
    const __half2_raw h01_raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23_raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed4 >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_raw));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_raw));
    f0 = f01.x;
    f1 = f01.y;
    f2 = f23.x;
    f3 = f23.y;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
#else
    return 1.0f / x;
#endif
}

// Minimum safe denominator for `448.0f * fast_rcp_f32(x)` and `448.0f / x`:
// Prevents both PTX `rcp.approx.ftz.f32` subnormal flush (`0 < x < 1.1755e-38f -> +Inf`) and
// `448.0f / x > FLT_MAX` overflow (`x <= 1.32e-36f -> +Inf`), which would turn sibling `0.0f * (+Inf)`
// weights into `NaN -> 0x7F (E4M3 NaN)` inside `__NV_SATFINITE` conversion and poison `mma.sync`.
constexpr float kFp8ScaleSafeMin = 1e-35f;

// Branchless round-to-nearest-even float -> 4-bit E2M1 nibble:
// Magnitudes: {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
__device__ __forceinline__ uint8_t quantize_e2m1_rne(float x) {
    const uint8_t sign = signbit(x) ? 0x8u : 0x0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    mag += (ax >  0.25f);
    mag += (ax >= 0.75f);
    mag += (ax >  1.25f);
    mag += (ax >= 1.75f);
    mag += (ax >  2.50f);
    mag += (ax >= 3.50f);
    mag += (ax >  5.00f);
    return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

// Single-cycle PRMT (__byte_perm) register unpack of 4 packed E2M1 nibbles -> 4 E4M3 FP8 bytes.
__device__ __forceinline__ uint32_t unpack_e2m1x4_to_e4m3x4(uint16_t packed4) {
    const uint32_t p = static_cast<uint32_t>(packed4);
    const uint32_t mag4 = __byte_perm(0x3C383000u, 0x4C484440u, p & 0x7777u);
    const uint32_t s = p & 0x8888u;
    const uint32_t sign4 = ((s & 0x0008u) << 4) |
                           ((s & 0x0080u) << 8) |
                           ((s & 0x0800u) << 12) |
                           ((s & 0x8000u) << 16);
    return mag4 | sign4;
}

// Zero-division exact normal E4M3 ratio PRMT lookup table (8 * 48 = 384 entries = 3 KiB):
// Indexed purely by integer ((kms_hi & 7) * 48 + (kms_hi - kms_lo)), matching full IEEE float
// division fp8_e4m3_to_f32(kms_lo) / fp8_e4m3_to_f32(kms_hi) bit-for-bit across all normal E4M3 pairs!
__constant__ uint2 kExactRatioE2m1Lut[384] = {
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A362E00u, 0x4A46423Eu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu},
    {0x37322A00u, 0x47423F3Au}, {0x36312900u, 0x46413E39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322E2600u, 0x423E3A36u}, {0x322D2500u, 0x423D3A35u},
    {0x312C2400u, 0x413C3934u}, {0x302B2300u, 0x403B3833u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2E292100u, 0x3E393631u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A261E00u, 0x3A36322Eu}, {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x27221A00u, 0x37322F2Au}, {0x26211900u, 0x36312E29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221E1600u, 0x322E2A26u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u},
    {0x1F1A1200u, 0x2F2A2722u}, {0x1E191100u, 0x2E292621u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A160E00u, 0x2A26221Eu}, {0x1A150D00u, 0x2A25221Du},
    {0x19140C00u, 0x2924211Cu}, {0x18130B00u, 0x2823201Bu}, {0x17120A00u, 0x27221F1Au}, {0x16110900u, 0x26211E19u}, {0x14100800u, 0x24201C18u}, {0x130F0800u, 0x231F1B17u},
    {0x120E0700u, 0x221E1A16u}, {0x120D0600u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x100B0600u, 0x201B1813u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0E090400u, 0x1E191611u},
    {0x3C383000u, 0x4C484440u}, {0x3B362E00u, 0x4B46433Eu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu},
    {0x37322A00u, 0x47423F3Au}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332E2600u, 0x433E3B36u}, {0x322D2500u, 0x423D3A35u}, {0x312C2400u, 0x413C3934u},
    {0x312C2400u, 0x413C3934u}, {0x302B2300u, 0x403B3833u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B261E00u, 0x3B36332Eu},
    {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x27221A00u, 0x37322F2Au}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231E1600u, 0x332E2B26u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u},
    {0x1F1A1200u, 0x2F2A2722u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B160E00u, 0x2B26231Eu}, {0x1A150D00u, 0x2A25221Du}, {0x19140C00u, 0x2924211Cu},
    {0x19140C00u, 0x2924211Cu}, {0x18130B00u, 0x2823201Bu}, {0x17120A00u, 0x27221F1Au}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130E0700u, 0x231E1B16u},
    {0x120D0700u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x110C0600u, 0x211C1914u}, {0x100B0500u, 0x201B1813u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B362E00u, 0x4B46433Eu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu}, {0x38322A00u, 0x4842403Au},
    {0x36322A00u, 0x46423E3Au}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332E2600u, 0x433E3B36u}, {0x322D2500u, 0x423D3A35u}, {0x312C2400u, 0x413C3934u},
    {0x302B2300u, 0x403B3833u}, {0x302A2200u, 0x403A3832u}, {0x2E2A2200u, 0x3E3A3632u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B261E00u, 0x3B36332Eu},
    {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x28221A00u, 0x3832302Au}, {0x26221A00u, 0x36322E2Au}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231E1600u, 0x332E2B26u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u}, {0x201A1200u, 0x302A2822u},
    {0x1E1A1200u, 0x2E2A2622u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B160E00u, 0x2B26231Eu}, {0x1A150D00u, 0x2A25221Du}, {0x19140C00u, 0x2924211Cu},
    {0x18130B00u, 0x2823201Bu}, {0x18120A00u, 0x2822201Au}, {0x16120A00u, 0x26221E1Au}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130E0700u, 0x231E1B16u},
    {0x120D0600u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x100B0600u, 0x201B1813u}, {0x100A0500u, 0x201A1812u}, {0x0E0A0500u, 0x1E1A1612u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu}, {0x37322A00u, 0x47423F3Au},
    {0x36312900u, 0x46413E39u}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322D2500u, 0x423D3A35u}, {0x312C2400u, 0x413C3934u},
    {0x302B2300u, 0x403B3833u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2E292100u, 0x3E393631u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x27221A00u, 0x37322F2Au}, {0x26211900u, 0x36312E29u}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u}, {0x1F1A1200u, 0x2F2A2722u},
    {0x1E191100u, 0x2E292621u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A150D00u, 0x2A25221Du}, {0x19140C00u, 0x2924211Cu},
    {0x18130B00u, 0x2823201Bu}, {0x17120A00u, 0x27221F1Au}, {0x16110900u, 0x26211E19u}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130F0700u, 0x231F1B17u},
    {0x120D0700u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x100B0500u, 0x201B1813u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0E090500u, 0x1E191611u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu}, {0x37322A00u, 0x47423F3Au},
    {0x36312900u, 0x46413E39u}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322D2500u, 0x423D3A35u}, {0x312C2400u, 0x413C3934u},
    {0x302B2300u, 0x403B3833u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2E292100u, 0x3E393631u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x27221A00u, 0x37322F2Au}, {0x26211900u, 0x36312E29u}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u}, {0x1F1A1200u, 0x2F2A2722u},
    {0x1E191100u, 0x2E292621u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A150D00u, 0x2A25221Du}, {0x19140C00u, 0x2924211Cu},
    {0x18130B00u, 0x2823201Bu}, {0x17120A00u, 0x27221F1Au}, {0x16110900u, 0x26211E19u}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130F0700u, 0x231F1B17u},
    {0x120D0700u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x100B0500u, 0x201B1813u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0E090500u, 0x1E191611u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A362E00u, 0x4A46423Eu}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu}, {0x37322A00u, 0x47423F3Au},
    {0x36312900u, 0x46413E39u}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322E2600u, 0x423E3A36u}, {0x312C2400u, 0x413C3934u},
    {0x302B2300u, 0x403B3833u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2E292100u, 0x3E393631u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A261E00u, 0x3A36322Eu}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x27221A00u, 0x37322F2Au}, {0x26211900u, 0x36312E29u}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221E1600u, 0x322E2A26u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u}, {0x1F1A1200u, 0x2F2A2722u},
    {0x1E191100u, 0x2E292621u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A160E00u, 0x2A26221Eu}, {0x19140C00u, 0x2924211Cu},
    {0x18130B00u, 0x2823201Bu}, {0x17120A00u, 0x27221F1Au}, {0x16110900u, 0x26211E19u}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130F0700u, 0x231F1B17u},
    {0x120E0700u, 0x221E1A16u}, {0x110C0600u, 0x211C1914u}, {0x100B0600u, 0x201B1813u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0E090500u, 0x1E191611u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A362E00u, 0x4A46423Eu}, {0x39352D00u, 0x4945413Du}, {0x39332B00u, 0x4943413Bu}, {0x37322A00u, 0x47423F3Au},
    {0x36312900u, 0x46413E39u}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322E2600u, 0x423E3A36u}, {0x312D2500u, 0x413D3935u},
    {0x312B2300u, 0x413B3933u}, {0x2F2A2200u, 0x3F3A3732u}, {0x2E292100u, 0x3E393631u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A261E00u, 0x3A36322Eu}, {0x29251D00u, 0x3935312Du}, {0x29231B00u, 0x3933312Bu}, {0x27221A00u, 0x37322F2Au}, {0x26211900u, 0x36312E29u}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221E1600u, 0x322E2A26u}, {0x211D1500u, 0x312D2925u}, {0x211B1300u, 0x312B2923u}, {0x1F1A1200u, 0x2F2A2722u},
    {0x1E191100u, 0x2E292621u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A160E00u, 0x2A26221Eu}, {0x19150D00u, 0x2925211Du},
    {0x19130B00u, 0x2923211Bu}, {0x17120A00u, 0x27221F1Au}, {0x16110900u, 0x26211E19u}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130F0700u, 0x231F1B17u},
    {0x120E0700u, 0x221E1A16u}, {0x110D0600u, 0x211D1915u}, {0x110B0600u, 0x211B1913u}, {0x0F0A0500u, 0x1F1A1712u}, {0x0E090500u, 0x1E191611u}, {0x0D090400u, 0x1D191511u},
    {0x3C383000u, 0x4C484440u}, {0x3B372F00u, 0x4B47433Fu}, {0x3A362E00u, 0x4A46423Eu}, {0x3A352D00u, 0x4A45423Du}, {0x39342C00u, 0x4944413Cu}, {0x38332B00u, 0x4843403Bu},
    {0x36322A00u, 0x46423E3Au}, {0x35312900u, 0x45413D39u}, {0x34302800u, 0x44403C38u}, {0x332F2700u, 0x433F3B37u}, {0x322E2600u, 0x423E3A36u}, {0x322D2500u, 0x423D3A35u},
    {0x312C2400u, 0x413C3934u}, {0x302B2300u, 0x403B3833u}, {0x2E2A2200u, 0x3E3A3632u}, {0x2D292100u, 0x3D393531u}, {0x2C282000u, 0x3C383430u}, {0x2B271F00u, 0x3B37332Fu},
    {0x2A261E00u, 0x3A36322Eu}, {0x2A251D00u, 0x3A35322Du}, {0x29241C00u, 0x3934312Cu}, {0x28231B00u, 0x3833302Bu}, {0x26221A00u, 0x36322E2Au}, {0x25211900u, 0x35312D29u},
    {0x24201800u, 0x34302C28u}, {0x231F1700u, 0x332F2B27u}, {0x221E1600u, 0x322E2A26u}, {0x221D1500u, 0x322D2A25u}, {0x211C1400u, 0x312C2924u}, {0x201B1300u, 0x302B2823u},
    {0x1E1A1200u, 0x2E2A2622u}, {0x1D191100u, 0x2D292521u}, {0x1C181000u, 0x2C282420u}, {0x1B170F00u, 0x2B27231Fu}, {0x1A160E00u, 0x2A26221Eu}, {0x1A150D00u, 0x2A25221Du},
    {0x19140C00u, 0x2924211Cu}, {0x18130B00u, 0x2823201Bu}, {0x16120A00u, 0x26221E1Au}, {0x15110900u, 0x25211D19u}, {0x14100800u, 0x24201C18u}, {0x130F0700u, 0x231F1B17u},
    {0x120E0700u, 0x221E1A16u}, {0x120D0600u, 0x221D1A15u}, {0x110C0600u, 0x211C1914u}, {0x100B0500u, 0x201B1813u}, {0x0E0A0500u, 0x1E1A1612u}, {0x0D090400u, 0x1D191511u}
};

__device__ __forceinline__ uint32_t unpack_e2m1x4_to_e4m3x4_lut(uint16_t packed4, uint2 lut) {
    const uint32_t p = static_cast<uint32_t>(packed4);
    const uint32_t mag4 = __byte_perm(lut.x, lut.y, p & 0x7777u);
    const uint32_t s = p & 0x8888u;
    const uint32_t sign4 = ((s & 0x0008u) << 4) |
                           ((s & 0x0080u) << 8) |
                           ((s & 0x0800u) << 12) |
                           ((s & 0x8000u) << 16);
    return mag4 | sign4;
}

// Normalized orthogonal 32-point Fast Walsh-Hadamard Transform (H_32^T = H_32, H_32^2 = I_32)
__device__ __forceinline__ float hadamard32_lane(float x, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float partner = __shfl_xor_sync(0xffffffffu, x, mask);
        x = (lane & mask) ? (partner - x) : (x + partner);
    }
    return x * 0.17677669529663687f;  // 1.0f / sqrt(32.0f)
}

// Ada SM89 native FP8 Tensor Core PTX instruction: D(16x8, f32) = A(16x32, e4m3) * B(32x8, e4m3) + C
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0.0f;
#endif
}

// Hardware 128-bit asynchronous global -> shared bypass copy (SM80+ / SM89)
__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_u32), "l"(gmem_ptr)
    );
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Hardware 32-bit asynchronous global -> shared copy for FP4 page scales (SM80+ / SM89)
__device__ __forceinline__ void cp_async_4B(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :
        : "r"(smem_u32), "l"(gmem_ptr)
    );
#else
    *reinterpret_cast<uint32_t*>(smem_ptr) = *reinterpret_cast<const uint32_t*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Helper: Decode an existing FP4 nibble from byte
__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
    const uint32_t e4 = unpack_e2m1x4_to_e4m3x4(static_cast<uint16_t>(nib & 0xFu)) & 0xFFu;
    return fp8_e4m3_to_f32(static_cast<uint8_t>(e4));
}

// -----------------------------------------------------------------------------
// Shared Cooperative 4-Warp Page Quantizer & Writer (FP4 / FP8)
// All tokens touching a single (phys_page, kv_head) are quantized inside ONE CTA.
// -----------------------------------------------------------------------------
template <bool kIsAoSoA = false>
__device__ __forceinline__ void write_page_cooperative_4warp(
    float (&s_k)[kPageSize][kHeadDim + 4],
    float (&s_v)[kPageSize][kHeadDim + 4],
    uint8_t (&s_vnib)[kPageSize][kHeadDim + 4],
    uint32_t present_mask,   // bitmask of slots 0..15 written in this launch
    bool is_fp8,
    size_t ph_idx,
    uint8_t* k_fp4_data,
    uint8_t* k_fp4_mscale,
    float*   k_fp4_pscale,
    uint8_t* v_fp4_data,
    uint8_t* v_fp4_mscale,
    float*   v_fp4_pscale,
    uint8_t* k_fp8_data,
    float*   k_fp8_scale,
    uint8_t* v_fp8_data,
    float*   v_fp8_scale,
    float k_present_max,
    float v_present_max,
    int warp_id,
    int lane,
    int tid_linear) {
    const bool init_fresh_page = (present_mask & 1u) != 0u;

    if (is_fp8) {
        uint8_t* kd_out = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float*   ks_out = k_fp8_scale + ph_idx * kPageSize;
        uint8_t* vd_out = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float*   vs_out = v_fp8_scale + ph_idx * kPageSize;

        for (int t = warp_id; t < kPageSize; t += 4) {
            if (present_mask & (1u << t)) {
                float km = 0.0f, vm = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    km = fmaxf(km, fabsf(s_k[t][b * 32 + lane]));
                    vm = fmaxf(vm, fabsf(s_v[t][b * 32 + lane]));
                }
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, mask));
                    vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, mask));
                }
                const float k_sc = (km > kFp8ScaleSafeMin) ? (km / 448.0f) : 1.0f;
                const float v_sc = (vm > kFp8ScaleSafeMin) ? (vm / 448.0f) : 1.0f;
                const float inv_k = (km > kFp8ScaleSafeMin) ? (448.0f / km) : 0.0f;
                const float inv_v = (vm > kFp8ScaleSafeMin) ? (448.0f / vm) : 0.0f;
                if (lane == 0) {
                    ks_out[t] = k_sc;
                    vs_out[t] = v_sc;
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int d = b * 32 + lane;
                    kd_out[t * kHeadDim + d] = f32_to_fp8_e4m3(s_k[t][d] * inv_k);
                    const int g = d >> 4;
                    const int c = d & 15;
                    vd_out[(g * 16 + c) * kPageSize + t] = f32_to_fp8_e4m3(s_v[t][d] * inv_v);
                }
            } else if (init_fresh_page) {
                // Sanitize unwritten tail slots so dirty 0xFF (E4M3 NaN) memory never leaks
                if (lane == 0) {
                    ks_out[t] = 1.0f;
                    vs_out[t] = 1.0f;
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int d = b * 32 + lane;
                    kd_out[t * kHeadDim + d] = 0u;
                    const int g = d >> 4;
                    const int c = d & 15;
                    vd_out[(g * 16 + c) * kPageSize + t] = 0u;
                }
            }
        }
        return;
    }

    // TIER_FP4_E2M1 cooperative page quantization
    constexpr size_t kDataStride   = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4PackedBytesPerPageHead;
    constexpr size_t kMScaleStride = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4MScaleBytesPerPageHead;
    constexpr size_t kPScaleStride = kIsAoSoA ? (kFp4VllmBlockHeadBytes / sizeof(float)) : 1;

    uint8_t* kd_out  = k_fp4_data   + ph_idx * kDataStride;
    uint8_t* kms_out = k_fp4_mscale + ph_idx * kMScaleStride;
    uint8_t* vd_out  = v_fp4_data   + ph_idx * kDataStride;
    uint8_t* vms_out = v_fp4_mscale + ph_idx * kMScaleStride;
    float*   kps_ptr = k_fp4_pscale + ph_idx * kPScaleStride;
    float*   vps_ptr = v_fp4_pscale + ph_idx * kPScaleStride;

    uint32_t encode_mask = present_mask;
    float k_ps = 1.0f;
    float v_ps = 1.0f;

    if (init_fresh_page) {
        const bool is_full = (present_mask == 0xFFFFu);
        const float headroom = is_full ? (6.0f * 448.0f) : (6.0f * 64.0f);
        k_ps = (k_present_max > 0.0f) ? fmaxf(k_present_max / headroom, 1e-7f) : 1.0f;
        v_ps = (v_present_max > 0.0f) ? fmaxf(v_present_max / headroom, 1e-7f) : 1.0f;
        if (tid_linear == 0) {
            *kps_ptr = k_ps;
            *vps_ptr = v_ps;
        }
        // Sanitize unwritten tail slots on fresh page init
        for (int t = warp_id; t < kPageSize; t += 4) {
            if (!(present_mask & (1u << t))) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int d = b * 32 + lane;
                    s_k[t][d] = 0.0f;
                    s_v[t][d] = 0.0f;
                    s_vnib[t][d] = 0u;
                }
                if (lane < kNumGroups) {
                    kms_out[t * kNumGroups + lane] = 0u;
                    vms_out[lane * kPageSize + t]  = 0u;
                }
                for (int idx = lane; idx < 64; idx += 32) {
                    kd_out[t * 64 + idx] = 0u;
                }
            }
        }
    } else {
        float old_k_ps = *kps_ptr;
        float old_v_ps = *vps_ptr;
        if (!isfinite(old_k_ps) || old_k_ps <= 0.0f) old_k_ps = 1.0f;
        if (!isfinite(old_v_ps) || old_v_ps <= 0.0f) old_v_ps = 1.0f;

        const int first_new_slot = __ffs(static_cast<int>(present_mask)) - 1;
        const bool k_overflow = (k_present_max > old_k_ps * (6.0f * 448.0f)) && (first_new_slot > 0);
        const bool v_overflow = (v_present_max > old_v_ps * (6.0f * 448.0f)) && (first_new_slot > 0);

        if (k_overflow || v_overflow) {
            // Single-CTA dynamic page rescale: recover prior slots 0..first_new_slot-1 and raise pscale
            for (int t = warp_id; t < first_new_slot; t += 4) {
                if (!(present_mask & (1u << t))) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int d = b * 32 + lane;
                        const int g = d >> 4;
                        const uint8_t kb = kd_out[t * 64 + (d >> 1)];
                        const uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
                        const float kms_f = fp8_e4m3_to_f32(kms_out[t * kNumGroups + g]);
                        s_k[t][d] = decode_e2m1_nibble(kn) * (old_k_ps * kms_f);

                        const uint8_t vb = vd_out[d * 8 + (t >> 1)];
                        const uint8_t vn = (t & 1) ? (vb >> 4) : (vb & 0xFu);
                        const float vms_f = fp8_e4m3_to_f32(vms_out[g * kPageSize + t]);
                        s_v[t][d] = decode_e2m1_nibble(vn) * (old_v_ps * vms_f);
                    }
                }
            }
            const float full_k_max = fmaxf(k_present_max, old_k_ps * (6.0f * 448.0f));
            const float full_v_max = fmaxf(v_present_max, old_v_ps * (6.0f * 448.0f));
            k_ps = k_overflow ? fmaxf(full_k_max / (6.0f * 128.0f), 1e-7f) : old_k_ps;
            v_ps = v_overflow ? fmaxf(full_v_max / (6.0f * 128.0f), 1e-7f) : old_v_ps;
            if (tid_linear == 0) {
                *kps_ptr = k_ps;
                *vps_ptr = v_ps;
            }
            encode_mask |= ((1u << first_new_slot) - 1u);
        } else {
            k_ps = old_k_ps;
            v_ps = old_v_ps;
        }
    }
    __syncthreads();

    // Quantize all active slots across the 4 warps using K=32 pair-aligned micro-scales
    for (int t = warp_id; t < kPageSize; t += 4) {
        if (!(encode_mask & (1u << t))) continue;
        #pragma unroll
        for (int pair = 0; pair < kNumPairs; ++pair) {
            const int sub_g = pair * 2 + (lane >> 4);  // 0..7
            const int ch_in_g = lane & 15;             // 0..15
            const int d = sub_g * 16 + ch_in_g;

            const float kval = s_k[t][d];
            const float vval = s_v[t][d];

            float kg_sub_max = fabsf(kval);
            float vg_sub_max = fabsf(vval);
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                kg_sub_max = fmaxf(kg_sub_max, __shfl_xor_sync(0xffffffffu, kg_sub_max, mask));
                vg_sub_max = fmaxf(vg_sub_max, __shfl_xor_sync(0xffffffffu, vg_sub_max, mask));
            }
            const uint8_t kms_b = f32_to_fp8_e4m3((kg_sub_max / 6.0f) / k_ps);
            const uint8_t vms_b = f32_to_fp8_e4m3((vg_sub_max / 6.0f) / v_ps);
            if (ch_in_g == 0) {
                kms_out[t * kNumGroups + sub_g] = kms_b;
                vms_out[sub_g * kPageSize + t]  = vms_b;
            }

            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_b);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_b);
            const uint8_t knib = (k_eff > 0.0f) ? quantize_e2m1_rne(kval / k_eff) : 0u;
            const uint8_t vnib = (v_eff > 0.0f) ? quantize_e2m1_rne(vval / v_eff) : 0u;

            s_vnib[t][d] = vnib;

            const uint8_t partner_knib = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, knib, 1));
            if ((ch_in_g & 1) == 0) {
                kd_out[t * 64 + (d >> 1)] = static_cast<uint8_t>((knib & 0xFu) | ((partner_knib & 0xFu) << 4));
            }
        }
    }
    __syncthreads();

    // Commit transposed V [8 groups, 16 channels, 8 packed_token_bytes] race-free
    for (int idx = tid_linear; idx < kFp4PackedBytesPerPageHead; idx += 128) {
        const int d_idx = idx >> 3;  // 0..127
        const int tb    = idx & 7;   // token pair (2*tb, 2*tb + 1)
        const bool has_lo = (encode_mask & (1u << (2 * tb))) != 0u;
        const bool has_hi = (encode_mask & (1u << (2 * tb + 1))) != 0u;
        if (init_fresh_page) {
            const uint8_t lo = has_lo ? (s_vnib[2 * tb][d_idx] & 0xFu) : 0u;
            const uint8_t hi = has_hi ? (s_vnib[2 * tb + 1][d_idx] & 0xFu) : 0u;
            vd_out[idx] = static_cast<uint8_t>(lo | (hi << 4));
        } else if (has_lo && has_hi) {
            const uint8_t lo = s_vnib[2 * tb][d_idx] & 0xFu;
            const uint8_t hi = s_vnib[2 * tb + 1][d_idx] & 0xFu;
            vd_out[idx] = static_cast<uint8_t>(lo | (hi << 4));
        } else if (has_lo || has_hi) {
            uint8_t cur = vd_out[idx];
            if (has_lo) cur = static_cast<uint8_t>((cur & 0xF0u) | (s_vnib[2 * tb][d_idx] & 0xFu));
            if (has_hi) cur = static_cast<uint8_t>((cur & 0x0Fu) | ((s_vnib[2 * tb + 1][d_idx] & 0xFu) << 4));
            vd_out[idx] = cur;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1a: 4-Warp Full-Page Prefill KV Writer (16 contiguous tokens -> 1 VPT page)
// Grid: (num_full_pages, num_kv_heads), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------
__global__ void write_kv_full_pages_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ token_vpt,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int pg_batch_idx = blockIdx.x;
    const int kv_head      = blockIdx.y;
    const int tid_linear   = threadIdx.x;
    const int warp_id      = tid_linear >> 5;
    const int lane         = tid_linear & 31;

    const int base_tok = pg_batch_idx * kPageSize;
    const uint32_t vpt = token_vpt[base_tok];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_wmax_k[4];
    __shared__ float s_wmax_v[4];

    float k_wmax = 0.0f;
    float v_wmax = 0.0f;

    for (int t = warp_id; t < kPageSize; t += 4) {
        const size_t base_off = (static_cast<size_t>(base_tok + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            float kv = __bfloat162float(k_bf16[base_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            float vv = __bfloat162float(v_bf16[base_off + d]);
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_wmax = fmaxf(k_wmax, fabsf(kv));
            v_wmax = fmaxf(v_wmax, fabsf(vv));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_wmax = fmaxf(k_wmax, __shfl_xor_sync(0xffffffffu, k_wmax, mask));
        v_wmax = fmaxf(v_wmax, __shfl_xor_sync(0xffffffffu, v_wmax, mask));
    }
    if (lane == 0) {
        s_wmax_k[warp_id] = k_wmax;
        s_wmax_v[warp_id] = v_wmax;
    }
    __syncthreads();

    const float k_page_max = fmaxf(fmaxf(s_wmax_k[0], s_wmax_k[1]), fmaxf(s_wmax_k[2], s_wmax_k[3]));
    const float v_page_max = fmaxf(fmaxf(s_wmax_v[0], s_wmax_v[1]), fmaxf(s_wmax_v[2], s_wmax_v[3]));
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    write_page_cooperative_4warp(
        s_k, s_v, s_vnib, 0xFFFFu, is_fp8, ph_idx,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        k_page_max, v_page_max, warp_id, lane, tid_linear);
}

// -----------------------------------------------------------------------------
// Kernel 1b: Race-Free Page-Grouped KV Writer (Partial tail pages, ragged chunks & decode)
// Grid: (num_tokens, num_kv_heads), Block: 128 threads (4 warps)
// Deduplicates touched physical pages on device so at most ONE CTA writes to any
// (vpt_page, kv_head), eliminating cross-CTA pscale races even under permuted slots.
// -----------------------------------------------------------------------------
__global__ void write_kv_pages_grouped_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ token_vpt,
    const int32_t* __restrict__ token_slot_in_pg,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_tokens,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int cand_idx   = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;

    const uint32_t my_vpt = token_vpt[cand_idx];
    // Fast O(1) exit for contiguous token runs targeting the same page
    if (cand_idx > 0 && token_vpt[cand_idx - 1] == my_vpt) {
        return;
    }

    __shared__ int s_slot_tok[kPageSize];
    __shared__ int s_abort;
    __shared__ uint32_t s_present_mask;

    if (tid_linear < kPageSize) {
        s_slot_tok[tid_linear] = -1;
    }
    if (tid_linear == 0) {
        s_abort = 0;
        s_present_mask = 0u;
    }
    __syncthreads();

    if (num_tokens == 1) {
        if (tid_linear == 0) {
            const int sl = token_slot_in_pg[0];
            if (sl >= 0 && sl < kPageSize) {
                s_slot_tok[sl] = 0;
                s_present_mask = (1u << sl);
            }
        }
    } else {
        for (int j = tid_linear; j < num_tokens; j += 128) {
            if (token_vpt[j] == my_vpt) {
                if (j < cand_idx) {
                    atomicExch(&s_abort, 1);
                } else {
                    const int sl = token_slot_in_pg[j];
                    if (sl >= 0 && sl < kPageSize) {
                        atomicMax(&s_slot_tok[sl], j);
                        atomicOr(&s_present_mask, (1u << sl));
                    }
                }
            }
        }
    }
    __syncthreads();

    if (s_abort != 0 || s_present_mask == 0u) {
        return;
    }

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_wmax_k[4];
    __shared__ float s_wmax_v[4];

    float k_wmax = 0.0f;
    float v_wmax = 0.0f;

    for (int t = warp_id; t < kPageSize; t += 4) {
        const int tok_idx = s_slot_tok[t];
        if (tok_idx < 0) continue;
        const size_t base_off = (static_cast<size_t>(tok_idx) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            float kv = __bfloat162float(k_bf16[base_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            float vv = __bfloat162float(v_bf16[base_off + d]);
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_wmax = fmaxf(k_wmax, fabsf(kv));
            v_wmax = fmaxf(v_wmax, fabsf(vv));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_wmax = fmaxf(k_wmax, __shfl_xor_sync(0xffffffffu, k_wmax, mask));
        v_wmax = fmaxf(v_wmax, __shfl_xor_sync(0xffffffffu, v_wmax, mask));
    }
    if (lane == 0) {
        s_wmax_k[warp_id] = k_wmax;
        s_wmax_v[warp_id] = v_wmax;
    }
    __syncthreads();

    const float k_present_max = fmaxf(fmaxf(s_wmax_k[0], s_wmax_k[1]), fmaxf(s_wmax_k[2], s_wmax_k[3]));
    const float v_present_max = fmaxf(fmaxf(s_wmax_v[0], s_wmax_v[1]), fmaxf(s_wmax_v[2], s_wmax_v[3]));

    const bool is_fp8 = (my_vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (my_vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    write_page_cooperative_4warp(
        s_k, s_v, s_vnib, s_present_mask, is_fp8, ph_idx,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        k_present_max, v_present_max, warp_id, lane, tid_linear);
}

// -----------------------------------------------------------------------------
// Kernel 1c: Device-Driven Batched Decode Single-Token Append (CUDA-Graph Safe)
// Grid: (batch_size, num_kv_heads), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------
__global__ void append_decode_kv_batch_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ block_table_vpt,
    const int32_t* __restrict__ seq_lens,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads,
    int max_pages_per_seq,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int batch_idx  = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;

    const int seq_len = seq_lens[batch_idx];
    if (seq_len <= 0) return;

    const int pos = seq_len - 1;
    const int logical_pg = pos >> 4;
    const int slot = pos & 15;
    if (logical_pg >= max_pages_per_seq) return;

    const uint32_t my_vpt = block_table_vpt[static_cast<size_t>(batch_idx) * max_pages_per_seq + logical_pg];
    const bool is_fp8 = (my_vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (my_vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_km;
    __shared__ float s_vm;

    if (warp_id == 0) {
        const size_t base_off = (static_cast<size_t>(batch_idx) * num_kv_heads + kv_head) * kHeadDim;
        float km = 0.0f, vm = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            float kv = __bfloat162float(k_bf16[base_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            float vv = __bfloat162float(v_bf16[base_off + d]);
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
            s_k[slot][d] = kv;
            s_v[slot][d] = vv;
            km = fmaxf(km, fabsf(kv));
            vm = fmaxf(vm, fabsf(vv));
        }
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, mask));
            vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, mask));
        }
        if (lane == 0) {
            s_km = km;
            s_vm = vm;
        }
    }
    __syncthreads();

    write_page_cooperative_4warp(
        s_k, s_v, s_vnib, (1u << slot), is_fp8, ph_idx,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        s_km, s_vm, warp_id, lane, tid_linear);
}

// -----------------------------------------------------------------------------
// Kernel 1d: vLLM V1 Strided Ragged reshape_and_cache + Tagged FP8 Sink/Recent Ring
// Grid: (num_tokens, num_kv_heads), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------
__device__ __forceinline__ int find_req_idx_for_token(
    const int32_t* __restrict__ query_start_loc,
    int num_reqs,
    int tok_idx) {
    int lo = 0;
    int hi = num_reqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (query_start_loc[mid] <= tok_idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__global__ void vllm_reshape_and_cache_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    int64_t k_tok_stride,
    const __nv_bfloat16* __restrict__ v_bf16,
    int64_t v_tok_stride,
    const float* __restrict__ k_smooth_inv,
    const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table,
    int block_table_stride,
    int num_reqs,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int32_t* __restrict__ fp8_ring_owner,
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int cand_idx   = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;

    const int64_t my_slot_raw = slot_mapping[cand_idx];
    if (my_slot_raw < 0) return;  // Skip vLLM CUDA-Graph PAD_SLOT_ID (-1)
    const uint32_t my_block = static_cast<uint32_t>(my_slot_raw >> 4);

    if (cand_idx > 0) {
        const int64_t prev_raw = slot_mapping[cand_idx - 1];
        if (prev_raw >= 0 && static_cast<uint32_t>(prev_raw >> 4) == my_block) {
            return;
        }
    }

    __shared__ int s_slot_tok[kPageSize];
    __shared__ int s_abort;
    __shared__ uint32_t s_present_mask;
    __shared__ int s_max_slot;

    if (tid_linear < kPageSize) s_slot_tok[tid_linear] = -1;
    if (tid_linear == 0) {
        s_abort = 0;
        s_present_mask = 0u;
        s_max_slot = 0;
    }
    __syncthreads();

    if (num_tokens == 1) {
        if (tid_linear == 0) {
            const int sl = static_cast<int>(my_slot_raw & 15);
            s_slot_tok[sl] = 0;
            s_present_mask = (1u << sl);
            s_max_slot = sl;
        }
    } else {
        for (int j = tid_linear; j < num_tokens; j += 128) {
            const int64_t raw_j = slot_mapping[j];
            if (raw_j >= 0 && static_cast<uint32_t>(raw_j >> 4) == my_block) {
                if (j < cand_idx) {
                    atomicExch(&s_abort, 1);
                } else {
                    const int sl = static_cast<int>(raw_j & 15);
                    atomicMax(&s_slot_tok[sl], j);
                    atomicOr(&s_present_mask, (1u << sl));
                    atomicMax(&s_max_slot, sl);
                }
            }
        }
    }
    __syncthreads();

    if (s_abort != 0 || s_present_mask == 0u) return;

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_wmax_k[4];
    __shared__ float s_wmax_v[4];

    float k_wmax = 0.0f;
    float v_wmax = 0.0f;

    for (int t = warp_id; t < kPageSize; t += 4) {
        const int tok_idx = s_slot_tok[t];
        if (tok_idx < 0) continue;
        const size_t k_off = static_cast<size_t>(tok_idx) * static_cast<size_t>(k_tok_stride) + kv_head * kHeadDim;
        const size_t v_off = static_cast<size_t>(tok_idx) * static_cast<size_t>(v_tok_stride) + kv_head * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            float kv = __bfloat162float(k_bf16[k_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            float vv = __bfloat162float(v_bf16[v_off + d]);
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_wmax = fmaxf(k_wmax, fabsf(kv));
            v_wmax = fmaxf(v_wmax, fabsf(vv));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_wmax = fmaxf(k_wmax, __shfl_xor_sync(0xffffffffu, k_wmax, mask));
        v_wmax = fmaxf(v_wmax, __shfl_xor_sync(0xffffffffu, v_wmax, mask));
    }
    if (lane == 0) {
        s_wmax_k[warp_id] = k_wmax;
        s_wmax_v[warp_id] = v_wmax;
    }
    __syncthreads();

    const float k_present_max = fmaxf(fmaxf(s_wmax_k[0], s_wmax_k[1]), fmaxf(s_wmax_k[2], s_wmax_k[3]));
    const float v_present_max = fmaxf(fmaxf(s_wmax_v[0], s_wmax_v[1]), fmaxf(s_wmax_v[2], s_wmax_v[3]));

    // 1. Always write through to primary FP4 block slab (100% eviction & prefix-cache safe)
    const size_t ph_fp4 = static_cast<size_t>(my_block) * num_kv_heads + kv_head;
    write_page_cooperative_4warp(
        s_k, s_v, s_vnib, s_present_mask, /*is_fp8=*/false, ph_fp4,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        nullptr, nullptr, nullptr, nullptr,
        k_present_max, v_present_max, warp_id, lane, tid_linear);

    // 2. Populate invariant root-block-indexed FP8 Sink (page 0) + Recent-3 (48-tok) ring cache
    if (num_fp8_rings > 0 && fp8_ring_owner != nullptr &&
        query_start_loc != nullptr && seq_lens != nullptr && block_table != nullptr && num_reqs > 0) {
        __shared__ int s_fp8_pg;
        __shared__ int s_valid_after;
        if (tid_linear == 0) {
            int target_fp8_pg = -1;
            int valid_after = s_max_slot + 1;
            const int req_idx = find_req_idx_for_token(query_start_loc, num_reqs, cand_idx);
            const int q_start = query_start_loc[req_idx];
            const int q_end   = query_start_loc[req_idx + 1];
            if (cand_idx >= q_start && cand_idx < q_end) {
                const int seq_len = seq_lens[req_idx];
                const int q_len   = q_end - q_start;
                const int tok_pos = (seq_len - q_len) + (cand_idx - q_start);
                const int logical_pg  = tok_pos >> 4;
                const int total_pages = (seq_len + kPageSize - 1) >> 4;
                if (logical_pg == 0 || logical_pg >= total_pages - 3) {
                    const uint32_t ring_mask = static_cast<uint32_t>(num_fp8_rings - 1);
                    const int32_t root_blk = block_table[req_idx * block_table_stride];
                    const uint32_t ring_id = static_cast<uint32_t>(root_blk) & ring_mask;
                    bool ring_collision = false;
                    for (int r = 0; r < req_idx; ++r) {
                        const uint32_t other_ring = static_cast<uint32_t>(block_table[r * block_table_stride]) & ring_mask;
                        if (other_ring == ring_id && block_table[r * block_table_stride] != root_blk) {
                            ring_collision = true;
                            break;
                        }
                    }
                    if (!ring_collision) {
                        const uint32_t fp8_pg = (logical_pg == 0)
                            ? (ring_id * 4u)
                            : (ring_id * 4u + 1u + static_cast<uint32_t>((logical_pg - 1) % 3));
                        const bool has_slot0 = (s_present_mask & 1u) != 0u;
                        if (has_slot0) {
                            target_fp8_pg = static_cast<int>(fp8_pg);
                        } else {
                            const int32_t cur_owner = fp8_ring_owner[fp8_pg];
                            if (cur_owner >= 0 && static_cast<uint32_t>(cur_owner >> 5) == my_block) {
                                target_fp8_pg = static_cast<int>(fp8_pg);
                            }
                        }
                    }
                }
            }
            s_fp8_pg = target_fp8_pg;
            s_valid_after = valid_after;
        }
        __syncthreads();

        if (s_fp8_pg >= 0) {
            // Re-load present tokens into s_k/s_v ONLY if overflow rescale modified prior slots (s_present_mask bits are still exact!)
            const size_t ph_fp8 = static_cast<size_t>(s_fp8_pg) * num_kv_heads + kv_head;
            write_page_cooperative_4warp(
                s_k, s_v, s_vnib, s_present_mask, /*is_fp8=*/true, ph_fp8,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
                k_present_max, v_present_max, warp_id, lane, tid_linear);
            __syncthreads();
            if (kv_head == 0 && tid_linear == 0) {
                fp8_ring_owner[s_fp8_pg] = static_cast<int32_t>((my_block << 5) | (s_valid_after & 0x1F));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: 4-Warp Live Streaming Allotrope FP8 -> FP4 Page Demotion Kernel
// Grid: (num_demote_pages, num_kv_heads), Block: 128 threads (4 warps)
// -----------------------------------------------------------------------------
__global__ void demote_fp8_pages_to_fp4_kernel(
    const uint32_t* __restrict__ src_fp8_phys_pages,
    const uint32_t* __restrict__ dst_fp4_phys_pages,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    int num_kv_heads) {
    const int idx        = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;

    const size_t src_ph = static_cast<size_t>(src_fp8_phys_pages[idx]) * num_kv_heads + kv_head;
    const size_t dst_ph = static_cast<size_t>(dst_fp4_phys_pages[idx]) * num_kv_heads + kv_head;

    const uint8_t* kd_in = k_fp8_data + src_ph * kFp8DataBytesPerPageHead;
    const float*   ks_in = k_fp8_scale + src_ph * kPageSize;
    const uint8_t* vd_in = v_fp8_data + src_ph * kFp8DataBytesPerPageHead;
    const float*   vs_in = v_fp8_scale + src_ph * kPageSize;

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_wmax_k[4];
    __shared__ float s_wmax_v[4];

    float k_wmax = 0.0f;
    float v_wmax = 0.0f;

    for (int t = warp_id; t < kPageSize; t += 4) {
        const float ksc = ks_in[t];
        const float vsc = vs_in[t];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const int g = d >> 4;
            const int c = d & 15;
            const float kv = fp8_e4m3_to_f32(kd_in[t * kHeadDim + d]) * ksc;
            const float vv = fp8_e4m3_to_f32(vd_in[(g * 16 + c) * kPageSize + t]) * vsc;
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_wmax = fmaxf(k_wmax, fabsf(kv));
            v_wmax = fmaxf(v_wmax, fabsf(vv));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_wmax = fmaxf(k_wmax, __shfl_xor_sync(0xffffffffu, k_wmax, mask));
        v_wmax = fmaxf(v_wmax, __shfl_xor_sync(0xffffffffu, v_wmax, mask));
    }
    if (lane == 0) {
        s_wmax_k[warp_id] = k_wmax;
        s_wmax_v[warp_id] = v_wmax;
    }
    __syncthreads();

    const float k_page_max = fmaxf(fmaxf(s_wmax_k[0], s_wmax_k[1]), fmaxf(s_wmax_k[2], s_wmax_k[3]));
    const float v_page_max = fmaxf(fmaxf(s_wmax_v[0], s_wmax_v[1]), fmaxf(s_wmax_v[2], s_wmax_v[3]));

    write_page_cooperative_4warp(
        s_k, s_v, s_vnib, 0xFFFFu, /*is_fp8=*/false, dst_ph,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        nullptr, nullptr, nullptr, nullptr,
        k_page_max, v_page_max, warp_id, lane, tid_linear);
}

// -----------------------------------------------------------------------------
// Kernel 3: Ada SM89 Full-K32 4-Warp cp.async FP8 Tensor-Core Paged Attention Core
// - 4 Warps (128 threads) per CTA, zero inter-warp barriers in page loop
// - Hardware 128-bit cp.async.cg.shared.global double-buffered prefetch:
//     * V prefetch overlaps with QK^T MMAs + 32-token Online Softmax
//     * Next-tile K prefetch overlaps with current-tile PV MMAs
// - 100% K=32 utilized mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32:
//     * QK^T fuses adjacent 16-ch micro-groups (32 channels = K=32) via shifted-LUT PRMT
//     * PV fuses pairs of 16-token pages (32 tokens = K=32) with register __shfl_sync scales
//     * FP8 PV quantizes P * V_scale ONCE per 32 tokens (eliminating 8x redundant quantize)
// - Fused single-kernel normalization & inverse H_32 output when num_splits == 1
// -----------------------------------------------------------------------------

struct ResolvedPage {
    size_t ph_idx;
    int valid_toks;
    bool is_fp8;
    bool active;
};

struct __align__(16) WarpTileStage {
    uint8_t k_buf[2][16 * 144];   // 2 * 2304 B (+16B row stride => 0 bank conflicts for FP4 80B & FP8 144B)
    uint8_t v_buf[2][2048];       // 2 * 2048 B (linear 0 bank conflicts for FP4 [128][8] & FP8 [128][16])
    uint8_t k_ms[2][128];         // 2 * 128 B  (FP4 E4M3 [16,8] or FP8 float [16])
    uint8_t v_ms[2][128];         // 2 * 128 B  (FP4 E4M3 [8,16] or FP8 float [16])
    float   s_P[2][8][17];        // 2 * 544 B  (+1 float padded => 0 bank conflicts)
};

struct EpilogueReduceWorkspace {
    float warp_o[4][kMaxGqaRatio][kHeadDim];
    float warp_m[4][kMaxGqaRatio];
    float warp_l[4][kMaxGqaRatio];
};

union __align__(16) SharedDecodeStorage {
    WarpTileStage stages[4];
    EpilogueReduceWorkspace reduce;
};

template <bool kIsAoSoA = false>
__device__ __forceinline__ void prefetch_k_page_async(
    WarpTileStage& ws,
    int sub,
    const ResolvedPage& pg,
    const uint8_t* k_fp4_data,
    const uint8_t* k_fp4_mscale,
    const uint8_t* k_fp8_data,
    const float*   k_fp8_scale,
    int lane) {
    if (!pg.active) return;
    if (!pg.is_fp8) {
        constexpr size_t kDataStride   = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4PackedBytesPerPageHead;
        constexpr size_t kMScaleStride = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4MScaleBytesPerPageHead;
        const uint8_t* k_src  = k_fp4_data   + pg.ph_idx * kDataStride;
        const uint8_t* ms_src = k_fp4_mscale + pg.ph_idx * kMScaleStride;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int chunk = i * 32 + lane;  // 0..63 (16B each = 1024B)
            const int t = chunk >> 2;
            const int c = chunk & 3;
            cp_async_16B(&ws.k_buf[sub][t * 80 + c * 16], k_src + chunk * 16);
        }
        if (lane < 8) {
            cp_async_16B(&ws.k_ms[sub][lane * 16], ms_src + lane * 16);
        }
    } else {
        const uint8_t* k8_src = k_fp8_data + pg.ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* s8_src = reinterpret_cast<const uint8_t*>(k_fp8_scale + pg.ph_idx * kPageSize);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = i * 32 + lane;  // 0..127 (16B each = 2048B)
            const int t = chunk >> 3;
            const int c = chunk & 7;
            cp_async_16B(&ws.k_buf[sub][t * 144 + c * 16], k8_src + chunk * 16);
        }
        if (lane < 4) {
            cp_async_16B(&ws.k_ms[sub][lane * 16], s8_src + lane * 16);
        }
    }
}

template <bool kIsAoSoA = false>
__device__ __forceinline__ void prefetch_v_page_async(
    WarpTileStage& ws,
    int sub,
    const ResolvedPage& pg,
    const uint8_t* v_fp4_data,
    const uint8_t* v_fp4_mscale,
    const uint8_t* v_fp8_data,
    const float*   v_fp8_scale,
    int lane) {
    if (!pg.active) return;
    if (!pg.is_fp8) {
        constexpr size_t kDataStride   = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4PackedBytesPerPageHead;
        constexpr size_t kMScaleStride = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4MScaleBytesPerPageHead;
        const uint8_t* v_src  = v_fp4_data   + pg.ph_idx * kDataStride;
        const uint8_t* ms_src = v_fp4_mscale + pg.ph_idx * kMScaleStride;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int chunk = i * 32 + lane;  // 0..63 (1024B)
            cp_async_16B(&ws.v_buf[sub][chunk * 16], v_src + chunk * 16);
        }
        if (lane < 8) {
            cp_async_16B(&ws.v_ms[sub][lane * 16], ms_src + lane * 16);
        }
    } else {
        const uint8_t* v8_src = v_fp8_data + pg.ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* s8_src = reinterpret_cast<const uint8_t*>(v_fp8_scale + pg.ph_idx * kPageSize);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int chunk = i * 32 + lane;  // 0..127 (2048B)
            cp_async_16B(&ws.v_buf[sub][chunk * 16], v8_src + chunk * 16);
        }
        if (lane < 4) {
            cp_async_16B(&ws.v_ms[sub][lane * 16], s8_src + lane * 16);
        }
    }
}

__device__ __forceinline__ void unpack_dual_k_fp4_branchless(
    uint32_t& a_first,
    uint32_t& a_second,
    float& sk_out,
    const uint8_t* row_ptr,
    uint16_t kms01,
    float k_ps,
    const uint2 (&s_ratio_lut)[384],
    int tid) {
    const uint32_t kms0 = kms01 & 0xFFu;
    const uint32_t kms1 = kms01 >> 8;
    const bool g0_hi = (kms0 >= kms1);
    const uint32_t kms_hi = g0_hi ? kms0 : kms1;
    const uint32_t kms_lo = g0_hi ? kms1 : kms0;

    if (kms_hi == 0u) {
        a_first = 0u;
        a_second = 0u;
        sk_out = 0.0f;
        return;
    }

    sk_out = k_ps * fp8_e4m3_to_f32(static_cast<uint8_t>(kms_hi));
    const uint16_t kp0 = *reinterpret_cast<const uint16_t*>(row_ptr + tid * 2);
    const uint16_t kp1 = *reinterpret_cast<const uint16_t*>(row_ptr + 8 + tid * 2);
    const uint16_t kp_hi = g0_hi ? kp0 : kp1;
    const uint16_t kp_lo = g0_hi ? kp1 : kp0;

    const uint32_t u_hi = unpack_e2m1x4_to_e4m3x4(kp_hi);
    const uint32_t diff = kms_hi - kms_lo;
    uint32_t u_lo = 0u;
    if (kms_lo >= 0x08u && diff < 48u) {
        u_lo = unpack_e2m1x4_to_e4m3x4_lut(kp_lo, s_ratio_lut[(kms_hi & 7u) * 48u + diff]);
    }
    a_first  = g0_hi ? u_hi : u_lo;
    a_second = g0_hi ? u_lo : u_hi;
}

template <bool kIsAoSoA = false>
__device__ __forceinline__ void compute_qkt_page_full_k32(
    float& s0, float& s1, float& s2, float& s3,
    const WarpTileStage& ws,
    int sub,
    const ResolvedPage& pg,
    const uint8_t (&s_Q_fp8)[kMaxGqaRatio][144],
    const float (&s_Q_scale)[kMaxGqaRatio][kNumPairs],
    const uint2 (&s_ratio_lut)[384],
    const float* k_fp4_pscale,
    int gid,
    int tid,
    int q0,
    int q1) {
    s0 = 0.0f; s1 = 0.0f; s2 = 0.0f; s3 = 0.0f;
    if (!pg.active || pg.valid_toks <= 0) {
        s0 = -INFINITY; s1 = -INFINITY; s2 = -INFINITY; s3 = -INFINITY;
        return;
    }

    const int valid_toks = pg.valid_toks;
    const bool ok0 = (gid < valid_toks);
    const bool ok1 = (gid + 8 < valid_toks);

    if (!pg.is_fp8) {
        constexpr size_t kPScaleStride = kIsAoSoA ? (kFp4VllmBlockHeadBytes / sizeof(float)) : 1;
        const float k_ps = k_fp4_pscale[pg.ph_idx * kPScaleStride];
        const uint8_t* kms_base = ws.k_ms[sub];

        #pragma unroll
        for (int pair = 0; pair < kNumPairs; ++pair) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float sk0 = 0.0f, sk1 = 0.0f;

            if (ok0) {
                const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&kms_base[gid * 8 + pair * 2]);
                unpack_dual_k_fp4_branchless(
                    a0, a2, sk0, &ws.k_buf[sub][gid * 80 + pair * 16], kms01, k_ps, s_ratio_lut, tid);
            }
            if (ok1) {
                const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&kms_base[(gid + 8) * 8 + pair * 2]);
                unpack_dual_k_fp4_branchless(
                    a1, a3, sk1, &ws.k_buf[sub][(gid + 8) * 80 + pair * 16], kms01, k_ps, s_ratio_lut, tid);
            }

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][pair * 32 + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][pair * 32 + 16 + tid * 4]);

            float d0, d1, d2, d3;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float sq0 = s_Q_scale[q0][pair];
            const float sq1 = s_Q_scale[q1][pair];
            s0 += d0 * (sk0 * sq0);
            s1 += d1 * (sk0 * sq1);
            s2 += d2 * (sk1 * sq0);
            s3 += d3 * (sk1 * sq1);
        }
    } else {
        const float* k8s = reinterpret_cast<const float*>(ws.k_ms[sub]);
        const float sk0 = ok0 ? k8s[gid] : 0.0f;
        const float sk1 = ok1 ? k8s[gid + 8] : 0.0f;

        #pragma unroll
        for (int pair = 0; pair < kNumPairs; ++pair) {
            const uint32_t a0 = ok0
                ? *reinterpret_cast<const uint32_t*>(&ws.k_buf[sub][gid * 144 + pair * 32 + tid * 4])
                : 0u;
            const uint32_t a2 = ok0
                ? *reinterpret_cast<const uint32_t*>(&ws.k_buf[sub][gid * 144 + pair * 32 + 16 + tid * 4])
                : 0u;
            const uint32_t a1 = ok1
                ? *reinterpret_cast<const uint32_t*>(&ws.k_buf[sub][(gid + 8) * 144 + pair * 32 + tid * 4])
                : 0u;
            const uint32_t a3 = ok1
                ? *reinterpret_cast<const uint32_t*>(&ws.k_buf[sub][(gid + 8) * 144 + pair * 32 + 16 + tid * 4])
                : 0u;

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][pair * 32 + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][pair * 32 + 16 + tid * 4]);

            float d0, d1, d2, d3;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float sq0 = s_Q_scale[q0][pair];
            const float sq1 = s_Q_scale[q1][pair];
            s0 += d0 * (sk0 * sq0);
            s1 += d1 * (sk0 * sq1);
            s2 += d2 * (sk1 * sq0);
            s3 += d3 * (sk1 * sq1);
        }
    }

    if (!ok0) { s0 = -INFINITY; s1 = -INFINITY; }
    if (!ok1) { s2 = -INFINITY; s3 = -INFINITY; }
}

__device__ __forceinline__ uint32_t compute_valid_byte_mask(int valid_toks, int tid) {
    if (valid_toks >= kPageSize) return 0xffffffffu;
    if (valid_toks <= 0) return 0u;
    uint32_t m = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (tid * 4 + i < valid_toks) {
            m |= (0xFFu << (i * 8));
        }
    }
    return m;
}

template <bool kIsAoSoA = false, typename PageResolver>
__device__ __forceinline__ void paged_attention_core_4warp(
    const __nv_bfloat16* __restrict__ q_tok_ptr,   // [num_q_heads, 128] for this query token
    const float* __restrict__ q_smooth,
    PageResolver resolver,
    int seq_len,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_tok_ptr,       // [num_q_heads, 128] for this query token (used when num_splits==1)
    float* __restrict__ lse_tok_ptr,               // optional [num_q_heads] float natural-log LSE (used when num_splits==1)
    size_t q_tok_idx,
    int split_idx,
    int kv_head,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;
    const int gid        = lane >> 2;  // 0..7
    const int tid        = lane & 3;   // 0..3

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int total_pages = (seq_len > 0) ? ((seq_len + kPageSize - 1) / kPageSize) : 0;
    const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
    const int pg_start = split_idx * pages_per_split;
    const int pg_end   = (pg_start + pages_per_split < total_pages) ? (pg_start + pages_per_split) : total_pages;

    if (pg_start >= pg_end) {
        if (num_splits == 1) {
            for (int ql = warp_id; ql < gqa_ratio; ql += 4) {
                const int qh = kv_head * gqa_ratio + ql;
                __nv_bfloat16* dst = out_tok_ptr + qh * kHeadDim;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    dst[b * 32 + lane] = __float2bfloat16(0.0f);
                }
                if (lse_tok_ptr != nullptr && lane == 0) {
                    lse_tok_ptr[qh] = -INFINITY;
                }
            }
        } else if (warp_id == 0) {
            for (int ql = lane; ql < gqa_ratio; ql += 32) {
                const int qh = kv_head * gqa_ratio + ql;
                const size_t ml_off = ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * 2;
                partial_ml[ml_off + 0] = -INFINITY;
                partial_ml[ml_off + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) uint8_t s_Q_fp8[kMaxGqaRatio][144];
    __shared__ float s_Q_scale[kMaxGqaRatio][kNumPairs];
    __shared__ uint2 s_ratio_lut[384];
    __shared__ SharedDecodeStorage smem;

    for (int i = tid_linear; i < 384; i += 128) {
        s_ratio_lut[i] = kExactRatioE2m1Lut[i];
    }

    // 4 warps cooperatively rotate Q by H_32, fold softmax_scale, and quantize Q per 32-ch pair to E4M3
    for (int ql = warp_id; ql < kMaxGqaRatio; ql += 4) {
        if (ql < gqa_ratio) {
            const int qh = kv_head * gqa_ratio + ql;
            const __nv_bfloat16* q_src = q_tok_ptr + qh * kHeadDim;
            #pragma unroll
            for (int pair = 0; pair < kNumPairs; ++pair) {
                const int d = pair * 32 + lane;
                float qv = __bfloat162float(q_src[d]);
                if (q_smooth != nullptr) qv *= q_smooth[d];
                if (apply_hadamard_k) qv = hadamard32_lane(qv, lane);
                qv *= softmax_scale;

                float pmax = fabsf(qv);
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, mask));
                }
                const float qsc = (pmax > kFp8ScaleSafeMin) ? (pmax / 448.0f) : 1.0f;
                const float inv_qsc = (pmax > kFp8ScaleSafeMin) ? (448.0f / pmax) : 0.0f;
                if (lane == 0) {
                    s_Q_scale[ql][pair] = qsc;
                }
                s_Q_fp8[ql][pair * 32 + lane] = f32_to_fp8_e4m3(qv * inv_qsc);
            }
        } else {
            #pragma unroll
            for (int pair = 0; pair < kNumPairs; ++pair) {
                s_Q_fp8[ql][pair * 32 + lane] = 0u;
            }
            if (lane < kNumPairs) {
                s_Q_scale[ql][lane] = 0.0f;
            }
        }
    }
    __syncthreads();

    WarpTileStage& ws = smem.stages[warp_id];
    // Zero s_P once so inactive GQA rows never contain uninitialized floats
    for (int i = lane; i < 2 * 8 * 17; i += 32) {
        (&ws.s_P[0][0][0])[i] = 0.0f;
    }
    __syncwarp();

    float m_run0 = -INFINITY;
    float m_run1 = -INFINITY;
    float l_run0 = 0.0f;
    float l_run1 = 0.0f;
    float acc_o[kNumGroups][4];
    #pragma unroll
    for (int g = 0; g < kNumGroups; ++g) {
        acc_o[g][0] = 0.0f;
        acc_o[g][1] = 0.0f;
        acc_o[g][2] = 0.0f;
        acc_o[g][3] = 0.0f;
    }

    const int q0 = tid * 2 + 0;
    const int q1 = tid * 2 + 1;

    const int num_pages_in_split = pg_end - pg_start;
    const int num_tiles = (num_pages_in_split + 1) >> 1;  // 2 pages (32 tokens) per tile

    auto resolve_tile_pair = [&](int tile_idx, ResolvedPage& p0, ResolvedPage& p1) {
        const int lpg0 = pg_start + tile_idx * 2;
        const int lpg1 = lpg0 + 1;
        p0 = resolver(lpg0, seq_len, total_pages, kv_head, num_kv_heads);
        if (lpg1 < pg_end) {
            p1 = resolver(lpg1, seq_len, total_pages, kv_head, num_kv_heads);
        } else {
            p1 = ResolvedPage{0, 0, false, false};
        }
    };

    // Prologue: asynchronous cp.async prefetch of K for first 32-token tile of this warp
    ResolvedPage cur_pg0{0, 0, false, false};
    ResolvedPage cur_pg1{0, 0, false, false};
    if (warp_id < num_tiles) {
        resolve_tile_pair(warp_id, cur_pg0, cur_pg1);
        prefetch_k_page_async<kIsAoSoA>(ws, 0, cur_pg0, k_fp4_data, k_fp4_mscale, k_fp8_data, k_fp8_scale, lane);
        prefetch_k_page_async<kIsAoSoA>(ws, 1, cur_pg1, k_fp4_data, k_fp4_mscale, k_fp8_data, k_fp8_scale, lane);
        cp_async_commit();
    }

    for (int tile = warp_id; tile < num_tiles; tile += 4) {
        // Wait for current tile's K pages to land in ws.k_buf[0..1]
        cp_async_wait_group<0>();
        __syncwarp();

        // Immediately stream current tile's V pages in the background while Tensor Cores execute QK^T + Softmax
        prefetch_v_page_async<kIsAoSoA>(ws, 0, cur_pg0, v_fp4_data, v_fp4_mscale, v_fp8_data, v_fp8_scale, lane);
        prefetch_v_page_async<kIsAoSoA>(ws, 1, cur_pg1, v_fp4_data, v_fp4_mscale, v_fp8_data, v_fp8_scale, lane);
        cp_async_commit();

        // 1. Full K=32 QK^T across both pages (32 tokens)
        float s0_a, s1_a, s2_a, s3_a;
        float s0_b, s1_b, s2_b, s3_b;
        compute_qkt_page_full_k32<kIsAoSoA>(s0_a, s1_a, s2_a, s3_a, ws, 0, cur_pg0, s_Q_fp8, s_Q_scale, s_ratio_lut, k_fp4_pscale, gid, tid, q0, q1);
        compute_qkt_page_full_k32<kIsAoSoA>(s0_b, s1_b, s2_b, s3_b, ws, 1, cur_pg1, s_Q_fp8, s_Q_scale, s_ratio_lut, k_fp4_pscale, gid, tid, q0, q1);

        // 2. Unified 32-token Online Softmax (halves accumulator rescaling vs 16-token tiles)
        float mp0 = fmaxf(fmaxf(s0_a, s2_a), fmaxf(s0_b, s2_b));
        float mp1 = fmaxf(fmaxf(s1_a, s3_a), fmaxf(s1_b, s3_b));
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, mask));
            mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, mask));
        }

        const float m_new0 = fmaxf(m_run0, mp0);
        const float m_new1 = fmaxf(m_run1, mp1);
        const float alpha0 = (m_run0 == -INFINITY) ? 0.0f : __expf(m_run0 - m_new0);
        const float alpha1 = (m_run1 == -INFINITY) ? 0.0f : __expf(m_run1 - m_new1);

        l_run0 *= alpha0;
        l_run1 *= alpha1;
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            acc_o[g][0] *= alpha0;
            acc_o[g][2] *= alpha0;
            acc_o[g][1] *= alpha1;
            acc_o[g][3] *= alpha1;
        }

        const bool ok0_a = cur_pg0.active && (gid < cur_pg0.valid_toks);
        const bool ok1_a = cur_pg0.active && (gid + 8 < cur_pg0.valid_toks);
        const bool ok0_b = cur_pg1.active && (gid < cur_pg1.valid_toks);
        const bool ok1_b = cur_pg1.active && (gid + 8 < cur_pg1.valid_toks);

        const float p0_a = (ok0_a && m_new0 > -INFINITY) ? __expf(s0_a - m_new0) : 0.0f;
        const float p2_a = (ok1_a && m_new0 > -INFINITY) ? __expf(s2_a - m_new0) : 0.0f;
        const float p1_a = (ok0_a && m_new1 > -INFINITY) ? __expf(s1_a - m_new1) : 0.0f;
        const float p3_a = (ok1_a && m_new1 > -INFINITY) ? __expf(s3_a - m_new1) : 0.0f;

        const float p0_b = (ok0_b && m_new0 > -INFINITY) ? __expf(s0_b - m_new0) : 0.0f;
        const float p2_b = (ok1_b && m_new0 > -INFINITY) ? __expf(s2_b - m_new0) : 0.0f;
        const float p1_b = (ok0_b && m_new1 > -INFINITY) ? __expf(s1_b - m_new1) : 0.0f;
        const float p3_b = (ok1_b && m_new1 > -INFINITY) ? __expf(s3_b - m_new1) : 0.0f;

        float l_tile0 = (p0_a + p2_a) + (p0_b + p2_b);
        float l_tile1 = (p1_a + p3_a) + (p1_b + p3_b);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, mask);
            l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, mask);
        }
        l_run0 += l_tile0;
        l_run1 += l_tile1;
        m_run0 = m_new0;
        m_run1 = m_new1;

        ws.s_P[0][q0][gid]     = p0_a;
        ws.s_P[0][q0][gid + 8] = p2_a;
        ws.s_P[0][q1][gid]     = p1_a;
        ws.s_P[0][q1][gid + 8] = p3_a;

        ws.s_P[1][q0][gid]     = p0_b;
        ws.s_P[1][q0][gid + 8] = p2_b;
        ws.s_P[1][q1][gid]     = p1_b;
        ws.s_P[1][q1][gid + 8] = p3_b;

        // Wait for current tile's V pages to arrive in ws.v_buf[0..1]
        cp_async_wait_group<0>();
        __syncwarp();

        // Immediately prefetch NEXT tile's K pages into ws.k_buf[0..1] while Tensor Cores execute PV
        ResolvedPage nxt_pg0{0, 0, false, false};
        ResolvedPage nxt_pg1{0, 0, false, false};
        if (tile + 4 < num_tiles) {
            resolve_tile_pair(tile + 4, nxt_pg0, nxt_pg1);
            prefetch_k_page_async<kIsAoSoA>(ws, 0, nxt_pg0, k_fp4_data, k_fp4_mscale, k_fp8_data, k_fp8_scale, lane);
            prefetch_k_page_async<kIsAoSoA>(ws, 1, nxt_pg1, k_fp4_data, k_fp4_mscale, k_fp8_data, k_fp8_scale, lane);
            cp_async_commit();
        }

        // 3. Full K=32 PV across 32 tokens (pg0 in K=0..15, pg1 in K=16..31), zero __syncwarp in g=0..7
        constexpr size_t kPScaleStride = kIsAoSoA ? (kFp4VllmBlockHeadBytes / sizeof(float)) : 1;
        const uint32_t vmask0 = cur_pg0.active ? compute_valid_byte_mask(cur_pg0.valid_toks, tid) : 0u;
        const uint32_t vmask1 = cur_pg1.active ? compute_valid_byte_mask(cur_pg1.valid_toks, tid) : 0u;

        const bool both_fp8 = (cur_pg0.is_fp8 && (!cur_pg1.active || cur_pg1.is_fp8));
        const bool both_full_fp4 = (!cur_pg0.is_fp8 && cur_pg0.valid_toks == kPageSize &&
                                    cur_pg1.active && !cur_pg1.is_fp8 && cur_pg1.valid_toks == kPageSize);

        if (both_full_fp4) {
            // Hot 99%-of-body fast-path: two full 16-token FP4 pages (32 tokens = 100% K=32), zero bounds/tier branches!
            const float v_ps0 = v_fp4_pscale[cur_pg0.ph_idx * kPScaleStride];
            const float v_ps1 = v_fp4_pscale[cur_pg1.ph_idx * kPScaleStride];
            const bool q_active = (gid < gqa_ratio);

            const float p0_0 = q_active ? (ws.s_P[0][gid][tid * 4 + 0] * v_ps0) : 0.0f;
            const float p0_1 = q_active ? (ws.s_P[0][gid][tid * 4 + 1] * v_ps0) : 0.0f;
            const float p0_2 = q_active ? (ws.s_P[0][gid][tid * 4 + 2] * v_ps0) : 0.0f;
            const float p0_3 = q_active ? (ws.s_P[0][gid][tid * 4 + 3] * v_ps0) : 0.0f;

            const float p1_0 = q_active ? (ws.s_P[1][gid][tid * 4 + 0] * v_ps1) : 0.0f;
            const float p1_1 = q_active ? (ws.s_P[1][gid][tid * 4 + 1] * v_ps1) : 0.0f;
            const float p1_2 = q_active ? (ws.s_P[1][gid][tid * 4 + 2] * v_ps1) : 0.0f;
            const float p1_3 = q_active ? (ws.s_P[1][gid][tid * 4 + 3] * v_ps1) : 0.0f;

            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                float vs0_0, vs0_1, vs0_2, vs0_3;
                float vs1_0, vs1_1, vs1_2, vs1_3;
                unpack4_e4m3_to_f32(*reinterpret_cast<const uint32_t*>(&ws.v_ms[0][g * 16 + tid * 4]), vs0_0, vs0_1, vs0_2, vs0_3);
                unpack4_e4m3_to_f32(*reinterpret_cast<const uint32_t*>(&ws.v_ms[1][g * 16 + tid * 4]), vs1_0, vs1_1, vs1_2, vs1_3);

                const float w0 = p0_0 * vs0_0;
                const float w1 = p0_1 * vs0_1;
                const float w2 = p0_2 * vs0_2;
                const float w3 = p0_3 * vs0_3;

                const float u0 = p1_0 * vs1_0;
                const float u1 = p1_1 * vs1_1;
                const float u2 = p1_2 * vs1_2;
                const float u3 = p1_3 * vs1_3;

                float rmax = fmaxf(
                    fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))),
                    fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

                const float p_sc    = (q_active && rmax > kFp8ScaleSafeMin) ? (rmax * (1.0f / 448.0f)) : 0.0f;
                const float inv_psc = (q_active && rmax > kFp8ScaleSafeMin) ? (448.0f * fast_rcp_f32(rmax)) : 0.0f;
                const uint32_t b0 = q_active ? pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc) : 0u;
                const uint32_t b1 = q_active ? pack4_e4m3(u0 * inv_psc, u1 * inv_psc, u2 * inv_psc, u3 * inv_psc) : 0u;
                const float ps0 = __shfl_sync(0xffffffffu, p_sc, q0 * 4);
                const float ps1 = __shfl_sync(0xffffffffu, p_sc, q1 * 4);

                const uint32_t a0 = unpack_e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(&ws.v_buf[0][(g * 16 + gid) * 8 + tid * 2]));
                const uint32_t a1 = unpack_e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(&ws.v_buf[0][(g * 16 + gid + 8) * 8 + tid * 2]));
                const uint32_t a2 = unpack_e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(&ws.v_buf[1][(g * 16 + gid) * 8 + tid * 2]));
                const uint32_t a3 = unpack_e2m1x4_to_e4m3x4(*reinterpret_cast<const uint16_t*>(&ws.v_buf[1][(g * 16 + gid + 8) * 8 + tid * 2]));

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                acc_o[g][0] += d0 * ps0;
                acc_o[g][1] += d1 * ps1;
                acc_o[g][2] += d2 * ps0;
                acc_o[g][3] += d3 * ps1;
            }
        } else if (both_fp8) {
            // Fair FP8 PV fast-path: per-token V_scale is invariant across g=0..7 -> quantize P*V_scale ONCE!
            const float* v8s0 = reinterpret_cast<const float*>(ws.v_ms[0]);
            const float* v8s1 = reinterpret_cast<const float*>(ws.v_ms[1]);
            const bool q_active = (gid < gqa_ratio);

            const float w0 = (q_active && tid * 4 + 0 < cur_pg0.valid_toks) ? (ws.s_P[0][gid][tid * 4 + 0] * v8s0[tid * 4 + 0]) : 0.0f;
            const float w1 = (q_active && tid * 4 + 1 < cur_pg0.valid_toks) ? (ws.s_P[0][gid][tid * 4 + 1] * v8s0[tid * 4 + 1]) : 0.0f;
            const float w2 = (q_active && tid * 4 + 2 < cur_pg0.valid_toks) ? (ws.s_P[0][gid][tid * 4 + 2] * v8s0[tid * 4 + 2]) : 0.0f;
            const float w3 = (q_active && tid * 4 + 3 < cur_pg0.valid_toks) ? (ws.s_P[0][gid][tid * 4 + 3] * v8s0[tid * 4 + 3]) : 0.0f;

            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (q_active && cur_pg1.active) {
                u0 = (tid * 4 + 0 < cur_pg1.valid_toks) ? (ws.s_P[1][gid][tid * 4 + 0] * v8s1[tid * 4 + 0]) : 0.0f;
                u1 = (tid * 4 + 1 < cur_pg1.valid_toks) ? (ws.s_P[1][gid][tid * 4 + 1] * v8s1[tid * 4 + 1]) : 0.0f;
                u2 = (tid * 4 + 2 < cur_pg1.valid_toks) ? (ws.s_P[1][gid][tid * 4 + 2] * v8s1[tid * 4 + 2]) : 0.0f;
                u3 = (tid * 4 + 3 < cur_pg1.valid_toks) ? (ws.s_P[1][gid][tid * 4 + 3] * v8s1[tid * 4 + 3]) : 0.0f;
            }

            float rmax = fmaxf(
                fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))),
                fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

            const float p_sc    = (q_active && rmax > kFp8ScaleSafeMin) ? (rmax * (1.0f / 448.0f)) : 0.0f;
            const float inv_psc = (q_active && rmax > kFp8ScaleSafeMin) ? (448.0f * fast_rcp_f32(rmax)) : 0.0f;
            const uint32_t b0 = q_active ? pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc) : 0u;
            const uint32_t b1 = (q_active && cur_pg1.active) ? pack4_e4m3(u0 * inv_psc, u1 * inv_psc, u2 * inv_psc, u3 * inv_psc) : 0u;
            const float ps0 = __shfl_sync(0xffffffffu, p_sc, q0 * 4);
            const float ps1 = __shfl_sync(0xffffffffu, p_sc, q1 * 4);

            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                const uint32_t a0 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[0][(g * 16 + gid) * 16 + tid * 4])) & vmask0;
                const uint32_t a1 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[0][(g * 16 + gid + 8) * 16 + tid * 4])) & vmask0;
                uint32_t a2 = 0u, a3 = 0u;
                if (cur_pg1.active) {
                    a2 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[1][(g * 16 + gid) * 16 + tid * 4])) & vmask1;
                    a3 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[1][(g * 16 + gid + 8) * 16 + tid * 4])) & vmask1;
                }

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                acc_o[g][0] += d0 * ps0;
                acc_o[g][1] += d1 * ps1;
                acc_o[g][2] += d2 * ps0;
                acc_o[g][3] += d3 * ps1;
            }
        } else {
            // Mixed / Dual-FP4 32-token full K=32 PV path
            const float v_ps0 = (!cur_pg0.is_fp8 && cur_pg0.active) ? v_fp4_pscale[cur_pg0.ph_idx * kPScaleStride] : 1.0f;
            const float v_ps1 = (!cur_pg1.is_fp8 && cur_pg1.active) ? v_fp4_pscale[cur_pg1.ph_idx * kPScaleStride] : 1.0f;
            const float* v8s0 = reinterpret_cast<const float*>(ws.v_ms[0]);
            const float* v8s1 = reinterpret_cast<const float*>(ws.v_ms[1]);
            const bool q_active = (gid < gqa_ratio);

            const float p0_0 = q_active ? ws.s_P[0][gid][tid * 4 + 0] : 0.0f;
            const float p0_1 = q_active ? ws.s_P[0][gid][tid * 4 + 1] : 0.0f;
            const float p0_2 = q_active ? ws.s_P[0][gid][tid * 4 + 2] : 0.0f;
            const float p0_3 = q_active ? ws.s_P[0][gid][tid * 4 + 3] : 0.0f;

            const float p1_0 = q_active ? ws.s_P[1][gid][tid * 4 + 0] : 0.0f;
            const float p1_1 = q_active ? ws.s_P[1][gid][tid * 4 + 1] : 0.0f;
            const float p1_2 = q_active ? ws.s_P[1][gid][tid * 4 + 2] : 0.0f;
            const float p1_3 = q_active ? ws.s_P[1][gid][tid * 4 + 3] : 0.0f;

            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (q_active) {
                    float vs0_0 = 0.0f, vs0_1 = 0.0f, vs0_2 = 0.0f, vs0_3 = 0.0f;
                    if (cur_pg0.active) {
                        if (!cur_pg0.is_fp8) {
                            const uint32_t m4 = *reinterpret_cast<const uint32_t*>(&ws.v_ms[0][g * 16 + tid * 4]);
                            unpack4_e4m3_to_f32(m4, vs0_0, vs0_1, vs0_2, vs0_3);
                            vs0_0 = (tid * 4 + 0 < cur_pg0.valid_toks) ? (v_ps0 * vs0_0) : 0.0f;
                            vs0_1 = (tid * 4 + 1 < cur_pg0.valid_toks) ? (v_ps0 * vs0_1) : 0.0f;
                            vs0_2 = (tid * 4 + 2 < cur_pg0.valid_toks) ? (v_ps0 * vs0_2) : 0.0f;
                            vs0_3 = (tid * 4 + 3 < cur_pg0.valid_toks) ? (v_ps0 * vs0_3) : 0.0f;
                        } else {
                            vs0_0 = (tid * 4 + 0 < cur_pg0.valid_toks) ? v8s0[tid * 4 + 0] : 0.0f;
                            vs0_1 = (tid * 4 + 1 < cur_pg0.valid_toks) ? v8s0[tid * 4 + 1] : 0.0f;
                            vs0_2 = (tid * 4 + 2 < cur_pg0.valid_toks) ? v8s0[tid * 4 + 2] : 0.0f;
                            vs0_3 = (tid * 4 + 3 < cur_pg0.valid_toks) ? v8s0[tid * 4 + 3] : 0.0f;
                        }
                    }
                    w0 = p0_0 * vs0_0;
                    w1 = p0_1 * vs0_1;
                    w2 = p0_2 * vs0_2;
                    w3 = p0_3 * vs0_3;

                    if (cur_pg1.active) {
                        float vs1_0, vs1_1, vs1_2, vs1_3;
                        if (!cur_pg1.is_fp8) {
                            const uint32_t m4 = *reinterpret_cast<const uint32_t*>(&ws.v_ms[1][g * 16 + tid * 4]);
                            unpack4_e4m3_to_f32(m4, vs1_0, vs1_1, vs1_2, vs1_3);
                            vs1_0 = (tid * 4 + 0 < cur_pg1.valid_toks) ? (v_ps1 * vs1_0) : 0.0f;
                            vs1_1 = (tid * 4 + 1 < cur_pg1.valid_toks) ? (v_ps1 * vs1_1) : 0.0f;
                            vs1_2 = (tid * 4 + 2 < cur_pg1.valid_toks) ? (v_ps1 * vs1_2) : 0.0f;
                            vs1_3 = (tid * 4 + 3 < cur_pg1.valid_toks) ? (v_ps1 * vs1_3) : 0.0f;
                        } else {
                            vs1_0 = (tid * 4 + 0 < cur_pg1.valid_toks) ? v8s1[tid * 4 + 0] : 0.0f;
                            vs1_1 = (tid * 4 + 1 < cur_pg1.valid_toks) ? v8s1[tid * 4 + 1] : 0.0f;
                            vs1_2 = (tid * 4 + 2 < cur_pg1.valid_toks) ? v8s1[tid * 4 + 2] : 0.0f;
                            vs1_3 = (tid * 4 + 3 < cur_pg1.valid_toks) ? v8s1[tid * 4 + 3] : 0.0f;
                        }
                        u0 = p1_0 * vs1_0;
                        u1 = p1_1 * vs1_1;
                        u2 = p1_2 * vs1_2;
                        u3 = p1_3 * vs1_3;
                    }
                }

                float rmax = fmaxf(
                    fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))),
                    fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

                const float p_sc    = (q_active && rmax > kFp8ScaleSafeMin) ? (rmax * (1.0f / 448.0f)) : 0.0f;
                const float inv_psc = (q_active && rmax > kFp8ScaleSafeMin) ? (448.0f * fast_rcp_f32(rmax)) : 0.0f;
                const uint32_t b0 = q_active ? pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc) : 0u;
                const uint32_t b1 = (q_active && cur_pg1.active) ? pack4_e4m3(u0 * inv_psc, u1 * inv_psc, u2 * inv_psc, u3 * inv_psc) : 0u;
                const float ps0 = __shfl_sync(0xffffffffu, p_sc, q0 * 4);
                const float ps1 = __shfl_sync(0xffffffffu, p_sc, q1 * 4);

                uint32_t a0 = 0u, a1 = 0u;
                if (cur_pg0.active) {
                    if (!cur_pg0.is_fp8) {
                        const uint16_t vp0 = *reinterpret_cast<const uint16_t*>(&ws.v_buf[0][(g * 16 + gid) * 8 + tid * 2]);
                        const uint16_t vp1 = *reinterpret_cast<const uint16_t*>(&ws.v_buf[0][(g * 16 + gid + 8) * 8 + tid * 2]);
                        a0 = unpack_e2m1x4_to_e4m3x4(vp0) & vmask0;
                        a1 = unpack_e2m1x4_to_e4m3x4(vp1) & vmask0;
                    } else {
                        a0 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[0][(g * 16 + gid) * 16 + tid * 4])) & vmask0;
                        a1 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[0][(g * 16 + gid + 8) * 16 + tid * 4])) & vmask0;
                    }
                }

                uint32_t a2 = 0u, a3 = 0u;
                if (cur_pg1.active) {
                    if (!cur_pg1.is_fp8) {
                        const uint16_t vp2 = *reinterpret_cast<const uint16_t*>(&ws.v_buf[1][(g * 16 + gid) * 8 + tid * 2]);
                        const uint16_t vp3 = *reinterpret_cast<const uint16_t*>(&ws.v_buf[1][(g * 16 + gid + 8) * 8 + tid * 2]);
                        a2 = unpack_e2m1x4_to_e4m3x4(vp2) & vmask1;
                        a3 = unpack_e2m1x4_to_e4m3x4(vp3) & vmask1;
                    } else {
                        a2 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[1][(g * 16 + gid) * 16 + tid * 4])) & vmask1;
                        a3 = (*reinterpret_cast<const uint32_t*>(&ws.v_buf[1][(g * 16 + gid + 8) * 16 + tid * 4])) & vmask1;
                    }
                }

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

                acc_o[g][0] += d0 * ps0;
                acc_o[g][1] += d1 * ps1;
                acc_o[g][2] += d2 * ps0;
                acc_o[g][3] += d3 * ps1;
            }
        }

        cur_pg0 = nxt_pg0;
        cur_pg1 = nxt_pg1;
    }

    // 4. CTA Epilogue: Merge 4 warps' online softmax accumulators in aliased shared memory
    __syncthreads();

    if (q0 < gqa_ratio) {
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            smem.reduce.warp_o[warp_id][q0][g * 16 + gid]     = acc_o[g][0];
            smem.reduce.warp_o[warp_id][q0][g * 16 + gid + 8] = acc_o[g][2];
        }
        if (gid == 0) {
            smem.reduce.warp_m[warp_id][q0] = m_run0;
            smem.reduce.warp_l[warp_id][q0] = l_run0;
        }
    }
    if (q1 < gqa_ratio) {
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            smem.reduce.warp_o[warp_id][q1][g * 16 + gid]     = acc_o[g][1];
            smem.reduce.warp_o[warp_id][q1][g * 16 + gid + 8] = acc_o[g][3];
        }
        if (gid == 0) {
            smem.reduce.warp_m[warp_id][q1] = m_run1;
            smem.reduce.warp_l[warp_id][q1] = l_run1;
        }
    }
    __syncthreads();

    for (int ql = warp_id; ql < gqa_ratio; ql += 4) {
        float m_acc = -INFINITY;
        float l_acc = 0.0f;
        float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = smem.reduce.warp_m[w][ql];
            const float lw = smem.reduce.warp_l[w][ql];
            if (lw <= 0.0f) continue;

            const float m_new = fmaxf(m_acc, mw);
            const float sc_old = (m_acc == -INFINITY) ? 0.0f : expf(m_acc - m_new);
            const float sc_new = expf(mw - m_new);
            l_acc = l_acc * sc_old + lw * sc_new;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                o_acc[b] = o_acc[b] * sc_old + smem.reduce.warp_o[w][ql][b * 32 + lane] * sc_new;
            }
            m_acc = m_new;
        }

        const int qh = kv_head * gqa_ratio + ql;
        if (num_splits == 1) {
            const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
            __nv_bfloat16* dst = out_tok_ptr + qh * kHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float val = o_acc[b] * inv_l;
                if (apply_hadamard_v) {
                    val = hadamard32_lane(val, lane);
                }
                dst[b * 32 + lane] = __float2bfloat16(val);
            }
            if (lse_tok_ptr != nullptr && lane == 0) {
                lse_tok_ptr[qh] = (l_acc > 0.0f) ? (m_acc + logf(l_acc)) : -INFINITY;
            }
        } else {
            float* po_out = partial_o + ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * kHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                po_out[b * 32 + lane] = o_acc[b];
            }
            if (lane == 0) {
                const size_t ml_off = ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * 2;
                partial_ml[ml_off + 0] = m_acc;
                partial_ml[ml_off + 1] = l_acc;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 3a: Standalone VPT Paged Decode Split-K Kernel (4 Warps = 128 Threads)
// Grid: (num_splits, num_kv_heads, batch_size), Block: 128 threads
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) paged_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const float* __restrict__ q_smooth,
    const uint32_t* __restrict__ block_table_vpt,
    const int32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ lse_out,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int split_idx = blockIdx.x;
    const int kv_head   = blockIdx.y;
    const int batch_idx = blockIdx.z;

    const int seq_len = seq_lens[batch_idx];
    const uint32_t* bt_row = block_table_vpt + static_cast<size_t>(batch_idx) * max_pages_per_seq;

    auto resolver = [bt_row](int logical_pg, int seq_l, int /*total_pgs*/, int kvh, int nkvh) -> ResolvedPage {
        const uint32_t vpt = bt_row[logical_pg];
        if ((vpt & kVptFocalSkipBit) != 0u) {
            return ResolvedPage{0, 0, false, false};
        }
        const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
        const uint32_t phys_pg = (vpt & kVptPhysMask);
        const int rem = seq_l - logical_pg * kPageSize;
        const int valid = (rem < kPageSize) ? ((rem > 0) ? rem : 0) : kPageSize;
        return ResolvedPage{
            static_cast<size_t>(phys_pg) * nkvh + kvh,
            valid,
            is_fp8,
            valid > 0
        };
    };

    const size_t tok_off = static_cast<size_t>(batch_idx) * num_q_heads * kHeadDim;
    const size_t lse_off = static_cast<size_t>(batch_idx) * num_q_heads;
    paged_attention_core_4warp(
        q_bf16 + tok_off,
        q_smooth,
        resolver,
        seq_len,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        partial_o, partial_ml,
        (out_bf16 != nullptr) ? (out_bf16 + tok_off) : nullptr,
        (lse_out != nullptr) ? (lse_out + lse_off) : nullptr,
        static_cast<size_t>(batch_idx),
        split_idx, kv_head, num_q_heads, num_kv_heads, num_splits,
        softmax_scale, apply_hadamard_k, apply_hadamard_v);
}

// -----------------------------------------------------------------------------
// Kernel 3b: vLLM V1 Strided Ragged & Batched Paged Attention Split-K Kernel
// Grid: (num_splits, num_kv_heads, num_query_tokens), Block: 128 threads
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) vllm_paged_attention_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    int64_t q_tok_stride,
    const float* __restrict__ q_smooth,
    const int32_t* __restrict__ block_table,
    int block_table_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    const int32_t* __restrict__ fp8_ring_owner,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t out_tok_stride,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int split_idx = blockIdx.x;
    const int kv_head   = blockIdx.y;
    const int q_tok_idx = blockIdx.z;

    int req_idx = q_tok_idx;
    int full_seq_len = 0;
    int causal_seq_len = 0;

    if (query_start_loc == nullptr) {
        // Pure decode fast-path (1 query token per request, 100% CUDA Graph friendly)
        if (req_idx < num_reqs) {
            full_seq_len = seq_lens[req_idx];
            causal_seq_len = full_seq_len;
        }
    } else {
        req_idx = find_req_idx_for_token(query_start_loc, num_reqs, q_tok_idx);
        const int q_start = query_start_loc[req_idx];
        const int q_end   = query_start_loc[req_idx + 1];
        if (q_tok_idx >= q_start && q_tok_idx < q_end) {
            full_seq_len = seq_lens[req_idx];
            const int q_len = q_end - q_start;
            const int q_off = q_tok_idx - q_start;
            causal_seq_len = full_seq_len - (q_len - 1 - q_off);
        }
    }

    const int32_t* bt_row = block_table + static_cast<size_t>(req_idx) * block_table_stride;
    const int full_total_pages = (full_seq_len + kPageSize - 1) >> 4;
    const uint32_t root_blk = (full_seq_len > 0) ? static_cast<uint32_t>(bt_row[0]) : 0u;

    auto resolver = [=](int logical_pg, int seq_l, int /*causal_pgs*/, int kvh, int nkvh) -> ResolvedPage {
        const uint32_t blk = static_cast<uint32_t>(bt_row[logical_pg]);
        const int rem_causal = seq_l - logical_pg * kPageSize;
        const int valid_causal = (rem_causal < kPageSize) ? ((rem_causal > 0) ? rem_causal : 0) : kPageSize;
        if (valid_causal <= 0) {
            return ResolvedPage{0, 0, false, false};
        }

        // Check if this block is resident in the lossless FP8 Sink/Recent-3 ring
        if (num_fp8_rings > 0 && fp8_ring_owner != nullptr &&
            (logical_pg == 0 || logical_pg >= full_total_pages - 3)) {
            const uint32_t ring_id = root_blk & static_cast<uint32_t>(num_fp8_rings - 1);
            const uint32_t fp8_pg = (logical_pg == 0)
                ? (ring_id * 4u)
                : (ring_id * 4u + 1u + static_cast<uint32_t>((logical_pg - 1) % 3));
            const int rem_full = full_seq_len - logical_pg * kPageSize;
            const int valid_full = (rem_full < kPageSize) ? ((rem_full > 0) ? rem_full : 0) : kPageSize;
            const int32_t expected_tag = static_cast<int32_t>((blk << 5) | (valid_full & 0x1F));
            if (fp8_ring_owner[fp8_pg] == expected_tag) {
                return ResolvedPage{
                    static_cast<size_t>(fp8_pg) * nkvh + kvh,
                    valid_causal,
                    true,
                    true
                };
            }
        }

        return ResolvedPage{
            static_cast<size_t>(blk) * nkvh + kvh,
            valid_causal,
            false,
            true
        };
    };

    const __nv_bfloat16* q_ptr = q_bf16 + static_cast<size_t>(q_tok_idx) * static_cast<size_t>(q_tok_stride);
    __nv_bfloat16* o_ptr = (out_bf16 != nullptr)
        ? (out_bf16 + static_cast<size_t>(q_tok_idx) * static_cast<size_t>(out_tok_stride))
        : nullptr;

    paged_attention_core_4warp(
        q_ptr,
        q_smooth,
        resolver,
        causal_seq_len,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        partial_o, partial_ml,
        o_ptr,
        nullptr,
        static_cast<size_t>(q_tok_idx),
        split_idx, kv_head, num_q_heads, num_kv_heads, num_splits,
        softmax_scale, apply_hadamard_k, apply_hadamard_v);
}

// -----------------------------------------------------------------------------
// Kernel 4: Split-K Log-Sum-Exp Reduction + Fused Output Inverse Hadamard H_32
// Grid: (num_q_heads, num_tokens_or_batch), Block: 32 threads (1 warp)
// -----------------------------------------------------------------------------
__global__ void paged_decode_reduce_strided_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t out_tok_stride,
    float* __restrict__ lse_out,
    int num_q_heads,
    int num_splits,
    int apply_hadamard_v) {
    const int qh      = blockIdx.x;
    const int tok_idx = blockIdx.y;
    const int lane    = threadIdx.x;

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t head_base = (static_cast<size_t>(tok_idx) * num_q_heads + qh) * num_splits;

    for (int s = 0; s < num_splits; ++s) {
        const float m_s = partial_ml[(head_base + s) * 2 + 0];
        const float l_s = partial_ml[(head_base + s) * 2 + 1];
        if (l_s <= 0.0f) continue;

        const float m_new = fmaxf(m_acc, m_s);
        const float scale_old = (m_acc == -INFINITY) ? 0.0f : expf(m_acc - m_new);
        const float scale_new = expf(m_s - m_new);

        l_acc = l_acc * scale_old + l_s * scale_new;
        const float* po = partial_o + (head_base + s) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            o_acc[b] = o_acc[b] * scale_old + po[b * 32 + lane] * scale_new;
        }
        m_acc = m_new;
    }

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok_idx) * static_cast<size_t>(out_tok_stride) + qh * kHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float val = o_acc[b] * inv_l;
        if (apply_hadamard_v) {
            val = hadamard32_lane(val, lane);
        }
        dst[b * 32 + lane] = __float2bfloat16(val);
    }
    if (lse_out != nullptr && lane == 0) {
        lse_out[static_cast<size_t>(tok_idx) * num_q_heads + qh] =
            (l_acc > 0.0f) ? (m_acc + logf(l_acc)) : -INFINITY;
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: Compressed Page Contiguous Pack & Unpack Kernels (128-bit / 64-bit Vectorized)
// Grid: (num_pages, num_kv_heads), Block: 128 threads
// -----------------------------------------------------------------------------
__device__ __forceinline__ void copy_bytes_vec_cta128(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    int num_bytes,
    int tid) {
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_mask & 15u) == 0u && (num_bytes & 15) == 0) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const int n4 = num_bytes >> 4;
        for (int i = tid; i < n4; i += 128) {
            d4[i] = s4[i];
        }
    } else if ((align_mask & 7u) == 0u && (num_bytes & 7) == 0) {
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        const uint2* s2 = reinterpret_cast<const uint2*>(src);
        const int n2 = num_bytes >> 3;
        for (int i = tid; i < n2; i += 128) {
            d2[i] = s2[i];
        }
    } else {
        for (int i = tid; i < num_bytes; i += 128) {
            dst[i] = src[i];
        }
    }
}

__global__ void pd_pack_pages_kernel(
    const uint32_t* __restrict__ src_vpt_pages,
    const int64_t* __restrict__ page_wire_offsets,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    uint8_t* __restrict__ wire_buffer,
    int num_kv_heads) {
    const int pg_i    = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid     = threadIdx.x;

    const uint32_t vpt = src_vpt_pages[pg_i];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (!is_fp8) {
        uint8_t* dst = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp4WireBytesPerPageHead;
        const uint8_t* kd  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        const uint8_t* kms = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        const uint8_t* vd  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        const uint8_t* vms = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        copy_bytes_vec_cta128(dst, kd, kFp4PackedBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + kFp4PackedBytesPerPageHead, vd, kFp4PackedBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + 2048, kms, kFp4MScaleBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + 2048 + 128, vms, kFp4MScaleBytesPerPageHead, tid);
        if (tid == 0) {
            const float kps = k_fp4_pscale[ph_idx];
            const float vps = v_fp4_pscale[ph_idx];
            if ((reinterpret_cast<uintptr_t>(dst + 2304) & 3u) == 0u) {
                *reinterpret_cast<float*>(dst + 2304) = kps;
                *reinterpret_cast<float*>(dst + 2308) = vps;
            } else {
                const uint8_t* kps_b = reinterpret_cast<const uint8_t*>(&kps);
                const uint8_t* vps_b = reinterpret_cast<const uint8_t*>(&vps);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    dst[2304 + b] = kps_b[b];
                    dst[2308 + b] = vps_b[b];
                }
            }
        }
    } else {
        uint8_t* dst = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp8WireBytesPerPageHead;
        const uint8_t* kd = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* vd = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* ks = reinterpret_cast<const uint8_t*>(k_fp8_scale + ph_idx * kPageSize);
        const uint8_t* vs = reinterpret_cast<const uint8_t*>(v_fp8_scale + ph_idx * kPageSize);

        copy_bytes_vec_cta128(dst, kd, kFp8DataBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + kFp8DataBytesPerPageHead, vd, kFp8DataBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + 4096, ks, kFp8ScaleBytesPerPageHead, tid);
        copy_bytes_vec_cta128(dst + 4096 + 64, vs, kFp8ScaleBytesPerPageHead, tid);
    }
}

__global__ void pd_unpack_pages_kernel(
    const uint8_t* __restrict__ wire_buffer,
    const uint32_t* __restrict__ dst_vpt_pages,
    const int64_t* __restrict__ page_wire_offsets,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads) {
    const int pg_i    = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid     = threadIdx.x;

    const uint32_t vpt = dst_vpt_pages[pg_i];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (!is_fp8) {
        const uint8_t* src = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp4WireBytesPerPageHead;
        uint8_t* kd  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* kms = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        uint8_t* vd  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* vms = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        copy_bytes_vec_cta128(kd, src, kFp4PackedBytesPerPageHead, tid);
        copy_bytes_vec_cta128(vd, src + kFp4PackedBytesPerPageHead, kFp4PackedBytesPerPageHead, tid);
        copy_bytes_vec_cta128(kms, src + 2048, kFp4MScaleBytesPerPageHead, tid);
        copy_bytes_vec_cta128(vms, src + 2048 + 128, kFp4MScaleBytesPerPageHead, tid);
        if (tid == 0) {
            if ((reinterpret_cast<uintptr_t>(src + 2304) & 3u) == 0u) {
                k_fp4_pscale[ph_idx] = *reinterpret_cast<const float*>(src + 2304);
                v_fp4_pscale[ph_idx] = *reinterpret_cast<const float*>(src + 2308);
            } else {
                float kps = 1.0f, vps = 1.0f;
                uint8_t* kps_b = reinterpret_cast<uint8_t*>(&kps);
                uint8_t* vps_b = reinterpret_cast<uint8_t*>(&vps);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    kps_b[b] = src[2304 + b];
                    vps_b[b] = src[2308 + b];
                }
                k_fp4_pscale[ph_idx] = kps;
                v_fp4_pscale[ph_idx] = vps;
            }
        }
    } else {
        const uint8_t* src = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp8WireBytesPerPageHead;
        uint8_t* kd = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        uint8_t* vd = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_fp8_scale + ph_idx * kPageSize);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_fp8_scale + ph_idx * kPageSize);

        copy_bytes_vec_cta128(kd, src, kFp8DataBytesPerPageHead, tid);
        copy_bytes_vec_cta128(vd, src + kFp8DataBytesPerPageHead, kFp8DataBytesPerPageHead, tid);
        copy_bytes_vec_cta128(ks, src + 4096, kFp8ScaleBytesPerPageHead, tid);
        copy_bytes_vec_cta128(vs, src + 4096 + 64, kFp8ScaleBytesPerPageHead, tid);
    }
}

// -----------------------------------------------------------------------------
// Kernel 6: Phase 3.1 vLLM V1 16B-Aligned Block-Local AoSoA (2320 B/page-head)
//           reshape_and_cache & paged_attention with Epoch-Cookie ABA Immunity
// -----------------------------------------------------------------------------
__global__ void vllm_reshape_and_cache_aosoa_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    int64_t k_tok_stride,
    const __nv_bfloat16* __restrict__ v_bf16,
    int64_t v_tok_stride,
    const float* __restrict__ k_smooth_inv,
    const int64_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ block_table,
    int block_table_stride,
    int num_reqs,
    uint8_t* __restrict__ kv_cache_aosoa,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int32_t* __restrict__ fp8_ring_owner,
    uint32_t* __restrict__ fp8_ring_cookie,
    uint32_t* __restrict__ ring_epoch_counter,
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int cand_idx   = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;

    const int64_t my_slot_raw = slot_mapping[cand_idx];
    if (my_slot_raw < 0) return;
    const uint32_t my_block = static_cast<uint32_t>(my_slot_raw >> 4);

    if (cand_idx > 0) {
        const int64_t prev_raw = slot_mapping[cand_idx - 1];
        if (prev_raw >= 0 && static_cast<uint32_t>(prev_raw >> 4) == my_block) {
            return;
        }
    }

    __shared__ int s_slot_tok[kPageSize];
    __shared__ int s_abort;
    __shared__ uint32_t s_present_mask;
    __shared__ int s_max_slot;

    if (tid_linear < kPageSize) s_slot_tok[tid_linear] = -1;
    if (tid_linear == 0) {
        s_abort = 0;
        s_present_mask = 0u;
        s_max_slot = 0;
    }
    __syncthreads();

    if (num_tokens == 1) {
        if (tid_linear == 0) {
            const int sl = static_cast<int>(my_slot_raw & 15);
            s_slot_tok[sl] = 0;
            s_present_mask = (1u << sl);
            s_max_slot = sl;
        }
    } else {
        for (int j = tid_linear; j < num_tokens; j += 128) {
            const int64_t raw_j = slot_mapping[j];
            if (raw_j >= 0 && static_cast<uint32_t>(raw_j >> 4) == my_block) {
                if (j < cand_idx) {
                    atomicExch(&s_abort, 1);
                } else {
                    const int sl = static_cast<int>(raw_j & 15);
                    atomicMax(&s_slot_tok[sl], j);
                    atomicOr(&s_present_mask, (1u << sl));
                    atomicMax(&s_max_slot, sl);
                }
            }
        }
    }
    __syncthreads();

    if (s_abort != 0 || s_present_mask == 0u) return;

    __shared__ float s_k[kPageSize][kHeadDim + 4];
    __shared__ float s_v[kPageSize][kHeadDim + 4];
    __shared__ uint8_t s_vnib[kPageSize][kHeadDim + 4];
    __shared__ float s_wmax_k[4];
    __shared__ float s_wmax_v[4];

    float k_wmax = 0.0f;
    float v_wmax = 0.0f;

    for (int t = warp_id; t < kPageSize; t += 4) {
        const int tok_idx = s_slot_tok[t];
        if (tok_idx < 0) continue;
        const size_t k_off = static_cast<size_t>(tok_idx) * static_cast<size_t>(k_tok_stride) + kv_head * kHeadDim;
        const size_t v_off = static_cast<size_t>(tok_idx) * static_cast<size_t>(v_tok_stride) + kv_head * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            float kv = __bfloat162float(k_bf16[k_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            float vv = __bfloat162float(v_bf16[v_off + d]);
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_wmax = fmaxf(k_wmax, fabsf(kv));
            v_wmax = fmaxf(v_wmax, fabsf(vv));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_wmax = fmaxf(k_wmax, __shfl_xor_sync(0xffffffffu, k_wmax, mask));
        v_wmax = fmaxf(v_wmax, __shfl_xor_sync(0xffffffffu, v_wmax, mask));
    }
    if (lane == 0) {
        s_wmax_k[warp_id] = k_wmax;
        s_wmax_v[warp_id] = v_wmax;
    }
    __syncthreads();

    const float k_present_max = fmaxf(fmaxf(s_wmax_k[0], s_wmax_k[1]), fmaxf(s_wmax_k[2], s_wmax_k[3]));
    const float v_present_max = fmaxf(fmaxf(s_wmax_v[0], s_wmax_v[1]), fmaxf(s_wmax_v[2], s_wmax_v[3]));

    uint8_t* k_fp4_d  = kv_cache_aosoa + 0;
    uint8_t* v_fp4_d  = kv_cache_aosoa + 1024;
    uint8_t* k_fp4_ms = kv_cache_aosoa + 2048;
    uint8_t* v_fp4_ms = kv_cache_aosoa + 2176;
    float*   k_fp4_ps = reinterpret_cast<float*>(kv_cache_aosoa + 2304);
    float*   v_fp4_ps = reinterpret_cast<float*>(kv_cache_aosoa + 2308);
    uint32_t* cookie_base = reinterpret_cast<uint32_t*>(kv_cache_aosoa + 2312);
    constexpr size_t kCookieStride = kFp4VllmBlockHeadBytes / sizeof(uint32_t);

    const size_t ph_fp4 = static_cast<size_t>(my_block) * num_kv_heads + kv_head;
    write_page_cooperative_4warp<true>(
        s_k, s_v, s_vnib, s_present_mask, /*is_fp8=*/false, ph_fp4,
        k_fp4_d, k_fp4_ms, k_fp4_ps,
        v_fp4_d, v_fp4_ms, v_fp4_ps,
        nullptr, nullptr, nullptr, nullptr,
        k_present_max, v_present_max, warp_id, lane, tid_linear);

    __shared__ uint32_t s_my_cookie;
    const bool has_slot0 = (s_present_mask & 1u) != 0u;
    if (tid_linear == 0) {
        uint32_t cval = 0u;
        if (has_slot0) {
            if (ring_epoch_counter != nullptr) {
                cval = atomicAdd(ring_epoch_counter, 1u) + 1u;
                if (cval == 0u) cval = atomicAdd(ring_epoch_counter, 1u) + 1u;
            } else {
                cval = 1u;
            }
            cookie_base[ph_fp4 * kCookieStride] = cval;
            cookie_base[ph_fp4 * kCookieStride + 1] = 0u;
        } else {
            cval = cookie_base[ph_fp4 * kCookieStride];
        }
        s_my_cookie = cval;
    }
    __syncthreads();

    if (num_fp8_rings > 0 && fp8_ring_owner != nullptr && fp8_ring_cookie != nullptr &&
        query_start_loc != nullptr && seq_lens != nullptr && block_table != nullptr && num_reqs > 0) {
        __shared__ int s_fp8_pg;
        __shared__ int s_valid_after;
        if (tid_linear == 0) {
            int target_fp8_pg = -1;
            int valid_after = s_max_slot + 1;
            const int req_idx = find_req_idx_for_token(query_start_loc, num_reqs, cand_idx);
            const int q_start = query_start_loc[req_idx];
            const int q_end   = query_start_loc[req_idx + 1];
            if (cand_idx >= q_start && cand_idx < q_end) {
                const int seq_len = seq_lens[req_idx];
                const int q_len   = q_end - q_start;
                const int tok_pos = (seq_len - q_len) + (cand_idx - q_start);
                const int logical_pg  = tok_pos >> 4;
                const int total_pages = (seq_len + kPageSize - 1) >> 4;
                if (logical_pg == 0 || logical_pg >= total_pages - 3) {
                    const uint32_t ring_mask = static_cast<uint32_t>(num_fp8_rings - 1);
                    const int32_t root_blk = block_table[req_idx * block_table_stride];
                    const uint32_t ring_id = static_cast<uint32_t>(root_blk) & ring_mask;
                    bool ring_collision = false;
                    for (int r = 0; r < req_idx; ++r) {
                        const uint32_t other_ring = static_cast<uint32_t>(block_table[r * block_table_stride]) & ring_mask;
                        if (other_ring == ring_id && block_table[r * block_table_stride] != root_blk) {
                            ring_collision = true;
                            break;
                        }
                    }
                    if (!ring_collision) {
                        const uint32_t fp8_pg = (logical_pg == 0)
                            ? (ring_id * 4u)
                            : (ring_id * 4u + 1u + static_cast<uint32_t>((logical_pg - 1) % 3));
                        const size_t ph_fp8_cand = static_cast<size_t>(fp8_pg) * num_kv_heads + kv_head;
                        if (has_slot0) {
                            target_fp8_pg = static_cast<int>(fp8_pg);
                        } else if (s_my_cookie != 0u) {
                            const int32_t cur_owner = fp8_ring_owner[ph_fp8_cand];
                            if (cur_owner >= 0 &&
                                static_cast<uint32_t>(cur_owner >> 5) == my_block &&
                                fp8_ring_cookie[ph_fp8_cand] == s_my_cookie) {
                                target_fp8_pg = static_cast<int>(fp8_pg);
                            }
                        }
                    }
                }
            }
            s_fp8_pg = target_fp8_pg;
            s_valid_after = valid_after;
        }
        __syncthreads();

        if (s_fp8_pg >= 0) {
            const size_t ph_fp8 = static_cast<size_t>(s_fp8_pg) * num_kv_heads + kv_head;
            write_page_cooperative_4warp<false>(
                s_k, s_v, s_vnib, s_present_mask, /*is_fp8=*/true, ph_fp8,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
                k_present_max, v_present_max, warp_id, lane, tid_linear);
            __syncthreads();
            if (tid_linear == 0) {
                fp8_ring_cookie[ph_fp8] = s_my_cookie;
                fp8_ring_owner[ph_fp8]  = static_cast<int32_t>((my_block << 5) | (s_valid_after & 0x1F));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) vllm_paged_attention_aosoa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    int64_t q_tok_stride,
    const float* __restrict__ q_smooth,
    const int32_t* __restrict__ block_table,
    int block_table_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ kv_cache_aosoa,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    const int32_t* __restrict__ fp8_ring_owner,
    const uint32_t* __restrict__ fp8_ring_cookie,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t out_tok_stride,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int split_idx = blockIdx.x;
    const int kv_head   = blockIdx.y;
    const int q_tok_idx = blockIdx.z;

    int req_idx = q_tok_idx;
    int full_seq_len = 0;
    int causal_seq_len = 0;

    if (query_start_loc == nullptr) {
        if (req_idx < num_reqs) {
            full_seq_len = seq_lens[req_idx];
            causal_seq_len = full_seq_len;
        }
    } else {
        req_idx = find_req_idx_for_token(query_start_loc, num_reqs, q_tok_idx);
        const int q_start = query_start_loc[req_idx];
        const int q_end   = query_start_loc[req_idx + 1];
        if (q_tok_idx >= q_start && q_tok_idx < q_end) {
            full_seq_len = seq_lens[req_idx];
            const int q_len = q_end - q_start;
            const int q_off = q_tok_idx - q_start;
            causal_seq_len = full_seq_len - (q_len - 1 - q_off);
        }
    }

    const int32_t* bt_row = block_table + static_cast<size_t>(req_idx) * block_table_stride;
    const int full_total_pages = (full_seq_len + kPageSize - 1) >> 4;
    const uint32_t root_blk = (full_seq_len > 0) ? static_cast<uint32_t>(bt_row[0]) : 0u;

    const uint8_t* k_fp4_d  = kv_cache_aosoa + 0;
    const uint8_t* v_fp4_d  = kv_cache_aosoa + 1024;
    const uint8_t* k_fp4_ms = kv_cache_aosoa + 2048;
    const uint8_t* v_fp4_ms = kv_cache_aosoa + 2176;
    const float*   k_fp4_ps = reinterpret_cast<const float*>(kv_cache_aosoa + 2304);
    const float*   v_fp4_ps = reinterpret_cast<const float*>(kv_cache_aosoa + 2308);
    const uint32_t* cookie_base = reinterpret_cast<const uint32_t*>(kv_cache_aosoa + 2312);
    constexpr size_t kCookieStride = kFp4VllmBlockHeadBytes / sizeof(uint32_t);

    auto resolver = [=](int logical_pg, int seq_l, int /*causal_pgs*/, int kvh, int nkvh) -> ResolvedPage {
        const uint32_t blk = static_cast<uint32_t>(bt_row[logical_pg]);
        const int rem_causal = seq_l - logical_pg * kPageSize;
        const int valid_causal = (rem_causal < kPageSize) ? ((rem_causal > 0) ? rem_causal : 0) : kPageSize;
        if (valid_causal <= 0) {
            return ResolvedPage{0, 0, false, false};
        }

        const size_t ph_fp4 = static_cast<size_t>(blk) * nkvh + kvh;
        if (num_fp8_rings > 0 && fp8_ring_owner != nullptr && fp8_ring_cookie != nullptr &&
            (logical_pg == 0 || logical_pg >= full_total_pages - 3)) {
            const uint32_t ring_id = root_blk & static_cast<uint32_t>(num_fp8_rings - 1);
            const uint32_t fp8_pg = (logical_pg == 0)
                ? (ring_id * 4u)
                : (ring_id * 4u + 1u + static_cast<uint32_t>((logical_pg - 1) % 3));
            const size_t ph_fp8 = static_cast<size_t>(fp8_pg) * nkvh + kvh;
            const int rem_full = full_seq_len - logical_pg * kPageSize;
            const int valid_full = (rem_full < kPageSize) ? ((rem_full > 0) ? rem_full : 0) : kPageSize;
            const int32_t expected_tag = static_cast<int32_t>((blk << 5) | (valid_full & 0x1F));
            const uint32_t blk_cookie = cookie_base[ph_fp4 * kCookieStride];
            if (blk_cookie != 0u &&
                fp8_ring_owner[ph_fp8] == expected_tag &&
                fp8_ring_cookie[ph_fp8] == blk_cookie) {
                return ResolvedPage{ph_fp8, valid_causal, true, true};
            }
        }

        return ResolvedPage{ph_fp4, valid_causal, false, true};
    };

    const __nv_bfloat16* q_ptr = q_bf16 + static_cast<size_t>(q_tok_idx) * static_cast<size_t>(q_tok_stride);
    __nv_bfloat16* o_ptr = (out_bf16 != nullptr)
        ? (out_bf16 + static_cast<size_t>(q_tok_idx) * static_cast<size_t>(out_tok_stride))
        : nullptr;

    paged_attention_core_4warp<true>(
        q_ptr,
        q_smooth,
        resolver,
        causal_seq_len,
        k_fp4_d, k_fp4_ms, k_fp4_ps,
        v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        partial_o, partial_ml,
        o_ptr,
        nullptr,
        static_cast<size_t>(q_tok_idx),
        split_idx, kv_head, num_q_heads, num_kv_heads, num_splits,
        softmax_scale, apply_hadamard_k, apply_hadamard_v);
}

// -----------------------------------------------------------------------------
// Kernel 7: Phase 3.2 Dual-Mode Sealed-Page Host Residual Codecs
//   Mode A: voronoi_8bpe      (Fixed-width 8.00 bpe = 2.00x, zero scale bytes)
//   Mode B: bitexact_sentinel (~9.82 bpe = 1.63x, 100.00% Bit-Exact IEEE BF16)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void e2m1_voronoi_bounds(uint8_t nib, float& L, float& R) {
    const uint8_t mag = nib & 0x7u;
    if (mag == 0u) {
        // quantize_e2m1_rne folds both -0 and +0 into nib == 0 covering [-0.25, +0.25]
        L = -0.25f;
        R =  0.25f;
        return;
    }
    float a = 0.25f, b = 0.75f;
    switch (mag) {
        case 1u: a = 0.25f; b = 0.75f; break;
        case 2u: a = 0.75f; b = 1.25f; break;
        case 3u: a = 1.25f; b = 1.75f; break;
        case 4u: a = 1.75f; b = 2.50f; break;
        case 5u: a = 2.50f; b = 3.50f; break;
        case 6u: a = 3.50f; b = 5.00f; break;
        default: a = 5.00f; b = 6.50f; break;  // covers E4M3 downward rounding up to 6.40
    }
    if ((nib & 0x8u) != 0u) {
        L = -b;
        R = -a;
    } else {
        L = a;
        R = b;
    }
}

// 4 warps (128 threads) per CTA; 1 warp per (page, kv_head) -> 0 smem, 0 barriers!
__global__ void encode_voronoi_residual_pages_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ fp4_phys_pages,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ residual_u8_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int pg_i    = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const uint32_t phys_pg = fp4_phys_pages[pg_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    uint8_t* k_q8_out = residual_u8_out + static_cast<size_t>(ph_local) * kResidualFixedBytesPerPageHead;
    uint8_t* v_q8_out = k_q8_out + (kPageSize * kHeadDim);

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const int g = d >> 4;

            float kv = __bfloat162float(k_bf16[tok_off + d]);
            if (k_smooth_inv != nullptr) kv *= k_smooth_inv[d];
            if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);

            const uint8_t kb = kd_in[t * 64 + (d >> 1)];
            const uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_in[t * kNumGroups + g]);
            uint8_t k_q8 = 0u;
            if (k_eff > 0.0f) {
                float Lk, Rk;
                e2m1_voronoi_bounds(kn, Lk, Rk);
                const float uk = kv / k_eff;
                const float nk = fminf(fmaxf((uk - Lk) / (Rk - Lk), 0.0f), 1.0f);
                k_q8 = static_cast<uint8_t>(__float2int_rn(nk * 255.0f));
            }
            k_q8_out[t * kHeadDim + d] = k_q8;

            float vv = __bfloat162float(v_bf16[tok_off + d]);
            if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);

            const uint8_t vb = vd_in[d * 8 + (t >> 1)];
            const uint8_t vn = (t & 1) ? (vb >> 4) : (vb & 0xFu);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_in[g * kPageSize + t]);
            uint8_t v_q8 = 0u;
            if (v_eff > 0.0f) {
                float Lv, Rv;
                e2m1_voronoi_bounds(vn, Lv, Rv);
                const float uv = vv / v_eff;
                const float nv = fminf(fmaxf((uv - Lv) / (Rv - Lv), 0.0f), 1.0f);
                v_q8 = static_cast<uint8_t>(__float2int_rn(nv * 255.0f));
            }
            v_q8_out[t * kHeadDim + d] = v_q8;
        }
    }
}

__global__ void reconstruct_voronoi_residual_pages_kernel(
    const uint32_t* __restrict__ fp4_phys_pages,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ residual_u8_in,
    const float* __restrict__ q_smooth,
    __nv_bfloat16* __restrict__ k_bf16_out,
    __nv_bfloat16* __restrict__ v_bf16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int pg_i    = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const uint32_t phys_pg = fp4_phys_pages[pg_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    const uint8_t* k_q8_in = residual_u8_in + static_cast<size_t>(ph_local) * kResidualFixedBytesPerPageHead;
    const uint8_t* v_q8_in = k_q8_in + (kPageSize * kHeadDim);

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const int g = d >> 4;

            const uint8_t kb = kd_in[t * 64 + (d >> 1)];
            const uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_in[t * kNumGroups + g]);
            float kv_hat = 0.0f;
            if (k_eff > 0.0f) {
                float Lk, Rk;
                e2m1_voronoi_bounds(kn, Lk, Rk);
                const float nk = static_cast<float>(k_q8_in[t * kHeadDim + d]) * (1.0f / 255.0f);
                kv_hat = (Lk + nk * (Rk - Lk)) * k_eff;
            }
            if (apply_hadamard_k) kv_hat = hadamard32_lane(kv_hat, lane);
            kv_hat *= qs_reg[b];
            k_bf16_out[tok_off + d] = __float2bfloat16(kv_hat);

            const uint8_t vb = vd_in[d * 8 + (t >> 1)];
            const uint8_t vn = (t & 1) ? (vb >> 4) : (vb & 0xFu);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_in[g * kPageSize + t]);
            float vv_hat = 0.0f;
            if (v_eff > 0.0f) {
                float Lv, Rv;
                e2m1_voronoi_bounds(vn, Lv, Rv);
                const float nv = static_cast<float>(v_q8_in[t * kHeadDim + d]) * (1.0f / 255.0f);
                vv_hat = (Lv + nv * (Rv - Lv)) * v_eff;
            }
            if (apply_hadamard_v) vv_hat = hadamard32_lane(vv_hat, lane);
            v_bf16_out[tok_off + d] = __float2bfloat16(vv_hat);
        }
    }
}

// Shared deterministic base-FP4 BF16 uint16_t predictors for Mode B (Bit-Exact Sentinel)
__device__ __forceinline__ uint16_t predict_base_k_u16(
    const uint8_t* kd_in,
    const uint8_t* kms_in,
    float k_ps,
    int t,
    int d,
    int lane,
    float qs_val,
    int apply_hadamard_k) {
    const int g = d >> 4;
    const uint8_t kb = kd_in[t * 64 + (d >> 1)];
    const uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
    const float k_eff = k_ps * fp8_e4m3_to_f32(kms_in[t * kNumGroups + g]);
    float k_hat = decode_e2m1_nibble(kn) * k_eff;
    if (apply_hadamard_k) k_hat = hadamard32_lane(k_hat, lane);
    k_hat *= qs_val;
    const __nv_bfloat16 bf = __float2bfloat16(k_hat);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ uint16_t predict_base_v_u16(
    const uint8_t* vd_in,
    const uint8_t* vms_in,
    float v_ps,
    int t,
    int d,
    int lane,
    int apply_hadamard_v) {
    const int g = d >> 4;
    const uint8_t vb = vd_in[d * 8 + (t >> 1)];
    const uint8_t vn = (t & 1) ? (vb >> 4) : (vb & 0xFu);
    const float v_eff = v_ps * fp8_e4m3_to_f32(vms_in[g * kPageSize + t]);
    float v_hat = decode_e2m1_nibble(vn) * v_eff;
    if (apply_hadamard_v) v_hat = hadamard32_lane(v_hat, lane);
    const __nv_bfloat16 bf = __float2bfloat16(v_hat);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__global__ void count_bitexact_sentinel_escapes_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ q_smooth,
    const uint32_t* __restrict__ fp4_phys_pages,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    int32_t* __restrict__ ph_esc_counts,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int pg_i    = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const uint32_t phys_pg = fp4_phys_pages[pg_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    int32_t esc_count = 0;
    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t k_hat_u16  = predict_base_k_u16(kd_in, kms_in, k_ps, t, d, lane, qs_reg[b], apply_hadamard_k);
            const uint16_t k_true_u16 = *reinterpret_cast<const uint16_t*>(&k_bf16[tok_off + d]);
            const int32_t dk = static_cast<int32_t>(k_true_u16) - static_cast<int32_t>(k_hat_u16);
            esc_count += __popc(__ballot_sync(0xffffffffu, dk < -127 || dk > 127));
        }
    }
    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t v_hat_u16  = predict_base_v_u16(vd_in, vms_in, v_ps, t, d, lane, apply_hadamard_v);
            const uint16_t v_true_u16 = *reinterpret_cast<const uint16_t*>(&v_bf16[tok_off + d]);
            const int32_t dv = static_cast<int32_t>(v_true_u16) - static_cast<int32_t>(v_hat_u16);
            esc_count += __popc(__ballot_sync(0xffffffffu, dv < -127 || dv > 127));
        }
    }
    if (lane == 0) {
        ph_esc_counts[ph_local] = esc_count;
    }
}

__global__ void exclusive_scan_i32_single_cta_kernel(int32_t* offsets, int n) {
    __shared__ int32_t s_warp_sums[32];
    __shared__ int32_t s_carry;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_carry = 0;
    __syncthreads();

    for (int base = 0; base < n; base += 1024) {
        const int idx = base + tid;
        const int32_t val = (idx < n) ? offsets[idx] : 0;

        int32_t scan = val;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int32_t n_val = __shfl_up_sync(0xffffffffu, scan, offset);
            if (lane >= offset) scan += n_val;
        }
        if (lane == 31) s_warp_sums[wid] = scan;
        __syncthreads();

        if (wid == 0) {
            int32_t wsum = s_warp_sums[lane];
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int32_t n_val = __shfl_up_sync(0xffffffffu, wsum, offset);
                if (lane >= offset) wsum += n_val;
            }
            s_warp_sums[lane] = wsum;
        }
        __syncthreads();

        const int32_t warp_prefix = (wid > 0) ? s_warp_sums[wid - 1] : 0;
        const int32_t total_chunk = s_warp_sums[31];
        const int32_t excl = s_carry + warp_prefix + (scan - val);
        if (idx < n) offsets[idx] = excl;
        __syncthreads();
        if (tid == 0) s_carry += total_chunk;
        __syncthreads();
    }
    if (tid == 0) {
        offsets[n] = s_carry;
    }
}

__global__ void encode_bitexact_sentinel_pages_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ q_smooth,
    const uint32_t* __restrict__ fp4_phys_pages,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const int32_t* __restrict__ ph_esc_offsets,
    int8_t* __restrict__ stream_i8_out,
    uint16_t* __restrict__ escape_u16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int pg_i    = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const uint32_t phys_pg = fp4_phys_pages[pg_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    int8_t* k_i8_out = stream_i8_out + static_cast<size_t>(ph_local) * kResidualFixedBytesPerPageHead;
    int8_t* v_i8_out = k_i8_out + (kPageSize * kHeadDim);
    int32_t esc_cursor = ph_esc_offsets[ph_local];
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t k_hat_u16  = predict_base_k_u16(kd_in, kms_in, k_ps, t, d, lane, qs_reg[b], apply_hadamard_k);
            const uint16_t k_true_u16 = *reinterpret_cast<const uint16_t*>(&k_bf16[tok_off + d]);
            const int32_t dk = static_cast<int32_t>(k_true_u16) - static_cast<int32_t>(k_hat_u16);
            const bool is_esc = (dk < -127 || dk > 127);
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                escape_u16_out[esc_cursor + rank] = k_true_u16;
                k_i8_out[t * kHeadDim + d] = static_cast<int8_t>(-128);
            } else {
                k_i8_out[t * kHeadDim + d] = static_cast<int8_t>(dk);
            }
            esc_cursor += __popc(ballot);
        }
    }
    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t v_hat_u16  = predict_base_v_u16(vd_in, vms_in, v_ps, t, d, lane, apply_hadamard_v);
            const uint16_t v_true_u16 = *reinterpret_cast<const uint16_t*>(&v_bf16[tok_off + d]);
            const int32_t dv = static_cast<int32_t>(v_true_u16) - static_cast<int32_t>(v_hat_u16);
            const bool is_esc = (dv < -127 || dv > 127);
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                escape_u16_out[esc_cursor + rank] = v_true_u16;
                v_i8_out[t * kHeadDim + d] = static_cast<int8_t>(-128);
            } else {
                v_i8_out[t * kHeadDim + d] = static_cast<int8_t>(dv);
            }
            esc_cursor += __popc(ballot);
        }
    }
}

__global__ void reconstruct_bitexact_sentinel_pages_kernel(
    const uint32_t* __restrict__ fp4_phys_pages,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const int8_t* __restrict__ stream_i8_in,
    const uint16_t* __restrict__ escape_u16_in,
    const int32_t* __restrict__ ph_esc_offsets,
    const float* __restrict__ q_smooth,
    __nv_bfloat16* __restrict__ k_bf16_out,
    __nv_bfloat16* __restrict__ v_bf16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int pg_i    = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const uint32_t phys_pg = fp4_phys_pages[pg_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    const int8_t* k_i8_in = stream_i8_in + static_cast<size_t>(ph_local) * kResidualFixedBytesPerPageHead;
    const int8_t* v_i8_in = k_i8_in + (kPageSize * kHeadDim);
    int32_t esc_cursor = ph_esc_offsets[ph_local];
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t k_hat_u16 = predict_base_k_u16(kd_in, kms_in, k_ps, t, d, lane, qs_reg[b], apply_hadamard_k);
            const int8_t code = k_i8_in[t * kHeadDim + d];
            const bool is_esc = (code == static_cast<int8_t>(-128));
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            uint16_t k_rec_u16;
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                k_rec_u16 = escape_u16_in[esc_cursor + rank];
            } else {
                k_rec_u16 = static_cast<uint16_t>(static_cast<int32_t>(k_hat_u16) + static_cast<int32_t>(code));
            }
            esc_cursor += __popc(ballot);
            k_bf16_out[tok_off + d] = *reinterpret_cast<const __nv_bfloat16*>(&k_rec_u16);
        }
    }
    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(pg_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t v_hat_u16 = predict_base_v_u16(vd_in, vms_in, v_ps, t, d, lane, apply_hadamard_v);
            const int8_t code = v_i8_in[t * kHeadDim + d];
            const bool is_esc = (code == static_cast<int8_t>(-128));
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            uint16_t v_rec_u16;
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                v_rec_u16 = escape_u16_in[esc_cursor + rank];
            } else {
                v_rec_u16 = static_cast<uint16_t>(static_cast<int32_t>(v_hat_u16) + static_cast<int32_t>(code));
            }
            esc_cursor += __popc(ballot);
            v_bf16_out[tok_off + d] = *reinterpret_cast<const __nv_bfloat16*>(&v_rec_u16);
        }
    }
}

// Phase 4 (GO-FULL): Single-launch coalesced UVA pinned-host -> GPU BF16 focal gather & reconstruct kernels
__global__ void reconstruct_voronoi_focal_pages_kernel(
    const uint32_t* __restrict__ focal_fp4_phys_pages,
    const int32_t* __restrict__ focal_residual_slots,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ residual_u8_pool,
    const float* __restrict__ q_smooth,
    __nv_bfloat16* __restrict__ k_bf16_out,
    __nv_bfloat16* __restrict__ v_bf16_out,
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_focal_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int focal_i = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const int32_t res_slot = focal_residual_slots[focal_i];
    if (res_slot < 0) return;

    const uint32_t phys_pg = focal_fp4_phys_pages[focal_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;
    const size_t pool_ph   = static_cast<size_t>(res_slot) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    const uint8_t* k_q8_in = residual_u8_pool + pool_ph * kResidualFixedBytesPerPageHead;
    const uint8_t* v_q8_in = k_q8_in + (kPageSize * kHeadDim);

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(focal_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const int g = d >> 4;

            const uint8_t kb = kd_in[t * 64 + (d >> 1)];
            const uint8_t kn = (d & 1) ? (kb >> 4) : (kb & 0xFu);
            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_in[t * kNumGroups + g]);
            float kv_hat = 0.0f;
            if (k_eff > 0.0f) {
                float Lk, Rk;
                e2m1_voronoi_bounds(kn, Lk, Rk);
                const float nk = static_cast<float>(k_q8_in[t * kHeadDim + d]) * (1.0f / 255.0f);
                kv_hat = (Lk + nk * (Rk - Lk)) * k_eff;
            }
            if (apply_hadamard_k) kv_hat = hadamard32_lane(kv_hat, lane);
            kv_hat *= qs_reg[b];
            k_bf16_out[tok_off + d] = __float2bfloat16(kv_hat);

            const uint8_t vb = vd_in[d * 8 + (t >> 1)];
            const uint8_t vn = (t & 1) ? (vb >> 4) : (vb & 0xFu);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_in[g * kPageSize + t]);
            float vv_hat = 0.0f;
            if (v_eff > 0.0f) {
                float Lv, Rv;
                e2m1_voronoi_bounds(vn, Lv, Rv);
                const float nv = static_cast<float>(v_q8_in[t * kHeadDim + d]) * (1.0f / 255.0f);
                vv_hat = (Lv + nv * (Rv - Lv)) * v_eff;
            }
            if (apply_hadamard_v) vv_hat = hadamard32_lane(vv_hat, lane);
            v_bf16_out[tok_off + d] = __float2bfloat16(vv_hat);
        }
    }
}

__global__ void reconstruct_bitexact_focal_pages_kernel(
    const uint32_t* __restrict__ focal_fp4_phys_pages,
    const int32_t* __restrict__ focal_residual_slots,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const int8_t* __restrict__ stream_i8_pool,
    const uint16_t* __restrict__ escape_u16_pool,
    const int32_t* __restrict__ ph_esc_offsets_pool,
    const float* __restrict__ q_smooth,
    __nv_bfloat16* __restrict__ k_bf16_out,
    __nv_bfloat16* __restrict__ v_bf16_out,
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int ph_local    = blockIdx.x * 4 + warp_in_cta;
    const int total_ph    = num_focal_pages * num_kv_heads;
    if (ph_local >= total_ph) return;

    const int focal_i = ph_local / num_kv_heads;
    const int kv_head = ph_local % num_kv_heads;
    const int32_t res_slot = focal_residual_slots[focal_i];
    if (res_slot < 0) return;

    const uint32_t phys_pg = focal_fp4_phys_pages[focal_i] & kVptPhysMask;
    const size_t slab_ph   = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;
    const size_t pool_ph   = static_cast<size_t>(res_slot) * num_kv_heads + kv_head;

    const uint8_t* kd_in  = k_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* kms_in = k_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    k_ps   = k_fp4_pscale[slab_ph];
    const uint8_t* vd_in  = v_fp4_data   + slab_ph * kFp4PackedBytesPerPageHead;
    const uint8_t* vms_in = v_fp4_mscale + slab_ph * kFp4MScaleBytesPerPageHead;
    const float    v_ps   = v_fp4_pscale[slab_ph];

    const int8_t* k_i8_in = stream_i8_pool + pool_ph * kResidualFixedBytesPerPageHead;
    const int8_t* v_i8_in = k_i8_in + (kPageSize * kHeadDim);
    int32_t esc_cursor = ph_esc_offsets_pool[pool_ph];
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    float qs_reg[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        qs_reg[b] = (q_smooth != nullptr) ? q_smooth[b * 32 + lane] : 1.0f;
    }

    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(focal_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t k_hat_u16 = predict_base_k_u16(kd_in, kms_in, k_ps, t, d, lane, qs_reg[b], apply_hadamard_k);
            const int8_t code = k_i8_in[t * kHeadDim + d];
            const bool is_esc = (code == static_cast<int8_t>(-128));
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            uint16_t k_rec_u16;
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                k_rec_u16 = escape_u16_pool[esc_cursor + rank];
            } else {
                k_rec_u16 = static_cast<uint16_t>(static_cast<int32_t>(k_hat_u16) + static_cast<int32_t>(code));
            }
            esc_cursor += __popc(ballot);
            k_bf16_out[tok_off + d] = *reinterpret_cast<const __nv_bfloat16*>(&k_rec_u16);
        }
    }
    for (int t = 0; t < kPageSize; ++t) {
        const size_t tok_off = (static_cast<size_t>(focal_i * kPageSize + t) * num_kv_heads + kv_head) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const uint16_t v_hat_u16 = predict_base_v_u16(vd_in, vms_in, v_ps, t, d, lane, apply_hadamard_v);
            const int8_t code = v_i8_in[t * kHeadDim + d];
            const bool is_esc = (code == static_cast<int8_t>(-128));
            const uint32_t ballot = __ballot_sync(0xffffffffu, is_esc);
            uint16_t v_rec_u16;
            if (is_esc) {
                const int rank = __popc(ballot & lane_lt_mask);
                v_rec_u16 = escape_u16_pool[esc_cursor + rank];
            } else {
                v_rec_u16 = static_cast<uint16_t>(static_cast<int32_t>(v_hat_u16) + static_cast<int32_t>(code));
            }
            esc_cursor += __popc(ballot);
            v_bf16_out[tok_off + d] = *reinterpret_cast<const __nv_bfloat16*>(&v_rec_u16);
        }
    }
}

template <typename T>
inline const T* resolve_uva_device_ptr(const T* ptr) {
    if (ptr == nullptr) return nullptr;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess && attr.devicePointer != nullptr) {
        return static_cast<const T*>(attr.devicePointer);
    }
    (void)cudaGetLastError();
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, const_cast<T*>(ptr), 0) == cudaSuccess && dev_ptr != nullptr) {
        return static_cast<const T*>(dev_ptr);
    }
    (void)cudaGetLastError();
    return ptr;
}

// -----------------------------------------------------------------------------
// Kernel 8: Phase 4 Ada SM89 Tile-Q Full-N8 Full-K32 4-Warp cp.async
//           FP4->PRMT->FP8-TC Paged Chunked-Prefill Core
// - Packs 64 (query_token, gqa_head) columns per CTA (2 N=8 MMA column groups/warp * 4 warps = 64 cols):
//     * At gqa_ratio == 2 (Qwen3-1.7B & Qwen3-VL-2B, 16 Q / 8 KV): 32 query tokens/CTA (32x KV read reduction!)
//     * At gqa_ratio == 4: 16 query tokens/CTA (16x KV read reduction!)
//     * Supports arbitrary gqa_ratio in [1..64] (incl. gqa_ratio == 7 on Qwen2.5-VL-7B) & arbitrary tail Q
// - Cooperative 128-thread cp.async double-buffered shared KV stages (`kv_stages[2]`, 32 KV tokens/stage)
// - Unpacks FP4 K & V registers ONCE per warp and reuses across both N=8 column groups (`cg = 0, 1`)
// - Exact causal continuation masking, `kVptFocalSkipBit`, optional `lse_out`, and zero-extra-pass `page_max_score_out`
// -----------------------------------------------------------------------------
constexpr int kTileQCols        = 64;
constexpr int kColsPerWarp      = 16;
constexpr int kColGroupsPerWarp = 2;

__device__ __forceinline__ void atomic_max_f32(float* addr, float val) {
    if (!isfinite(val)) return;
    int* addr_i = reinterpret_cast<int*>(addr);
    int old_i = *addr_i;
    while (val > __int_as_float(old_i)) {
        const int assumed = old_i;
        old_i = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old_i == assumed) break;
    }
}

struct __align__(16) SharedKVStagePair {
    uint8_t k_buf[2][16 * 144];   // 2 * 2304 B
    uint8_t v_buf[2][2048];       // 2 * 2048 B
    uint8_t k_ms[2][128];         // 2 * 128 B
    uint8_t v_ms[2][128];         // 2 * 128 B
    float   kv_ps[2][2];          // 16 B ([sub][0] = k_ps, [sub][1] = v_ps)
};

struct __align__(16) TileQMainStorage {
    SharedKVStagePair kv_stages[3];                // 27,696 B (3-stage cp.async ring -> 2 tiles/CTA, 4 tiles/SM in flight)
    float             s_k_scale[2][kNumPairs][kPageSize]; // 512 B (cooperatively unpacked K scale [sub][pair][tok])
    float             s_v_tok_scale[2][kPageSize]; // 128 B (per-token V scale [sub][tok], invariant over g=0..7!)
    float             s_P[4][2][8][17];            // 4,352 B (+1 float pad -> 0 bank conflicts, reused across cg=0,1)
    uint8_t           s_Q_fp8[kTileQCols][144];    // 9,216 B
    float             s_Q_scale[kTileQCols][kNumPairs]; // 1,024 B
};

struct __align__(16) TileQEpilogueStorage {
    float col_o[kTileQCols][kHeadDim + 4];       // 33,792 B (+4 float pad -> 0 bank conflicts)
    float col_m[kTileQCols];                     // 256 B
    float col_l[kTileQCols];                     // 256 B
};

union __align__(16) SharedTileQStorage {
    TileQMainStorage     main;
    TileQEpilogueStorage epilogue;
};

template <bool kIsAoSoA = false>
__device__ __forceinline__ void prefetch_kv_page_cta128_async(
    SharedKVStagePair& st,
    int sub,
    const ResolvedPage& pg,
    const uint8_t* k_fp4_data,
    const uint8_t* k_fp4_mscale,
    const float*   k_fp4_pscale,
    const uint8_t* v_fp4_data,
    const uint8_t* v_fp4_mscale,
    const float*   v_fp4_pscale,
    const uint8_t* k_fp8_data,
    const float*   k_fp8_scale,
    const uint8_t* v_fp8_data,
    const float*   v_fp8_scale,
    int tid_linear) {
    if (!pg.active) return;
    if (!pg.is_fp8) {
        constexpr size_t kDataStride   = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4PackedBytesPerPageHead;
        constexpr size_t kMScaleStride = kIsAoSoA ? kFp4VllmBlockHeadBytes : kFp4MScaleBytesPerPageHead;
        constexpr size_t kPScaleStride = kIsAoSoA ? (kFp4VllmBlockHeadBytes / sizeof(float)) : 1;
        if (tid_linear < 64) {
            const uint8_t* k_src = k_fp4_data + pg.ph_idx * kDataStride;
            const int t = tid_linear >> 2;
            const int c = tid_linear & 3;
            cp_async_16B(&st.k_buf[sub][t * 80 + c * 16], k_src + tid_linear * 16);
        } else {
            const uint8_t* v_src = v_fp4_data + pg.ph_idx * kDataStride;
            const int chunk = tid_linear - 64;
            cp_async_16B(&st.v_buf[sub][chunk * 16], v_src + chunk * 16);
        }
        if (tid_linear < 8) {
            const uint8_t* kms_src = k_fp4_mscale + pg.ph_idx * kMScaleStride;
            cp_async_16B(&st.k_ms[sub][tid_linear * 16], kms_src + tid_linear * 16);
        } else if (tid_linear < 16) {
            const uint8_t* vms_src = v_fp4_mscale + pg.ph_idx * kMScaleStride;
            const int chunk = tid_linear - 8;
            cp_async_16B(&st.v_ms[sub][chunk * 16], vms_src + chunk * 16);
        } else if (tid_linear == 16) {
            cp_async_4B(&st.kv_ps[sub][0], k_fp4_pscale + pg.ph_idx * kPScaleStride);
        } else if (tid_linear == 17) {
            cp_async_4B(&st.kv_ps[sub][1], v_fp4_pscale + pg.ph_idx * kPScaleStride);
        }
    } else {
        const uint8_t* k8_src = k_fp8_data + pg.ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* v8_src = v_fp8_data + pg.ph_idx * kFp8DataBytesPerPageHead;
        const int t = tid_linear >> 3;
        const int c = tid_linear & 7;
        cp_async_16B(&st.k_buf[sub][t * 144 + c * 16], k8_src + tid_linear * 16);
        cp_async_16B(&st.v_buf[sub][tid_linear * 16], v8_src + tid_linear * 16);
        if (tid_linear < 4) {
            const uint8_t* ks_src = reinterpret_cast<const uint8_t*>(k_fp8_scale + pg.ph_idx * kPageSize);
            cp_async_16B(&st.k_ms[sub][tid_linear * 16], ks_src + tid_linear * 16);
        } else if (tid_linear < 8) {
            const uint8_t* vs_src = reinterpret_cast<const uint8_t*>(v_fp8_scale + pg.ph_idx * kPageSize);
            const int chunk = tid_linear - 4;
            cp_async_16B(&st.v_ms[sub][chunk * 16], vs_src + chunk * 16);
        }
    }
}

__device__ __forceinline__ uint32_t unpack_v4_scaled_e4m3(uint16_t vp4, uint32_t vms4) {
    float e0, e1, e2, e3;
    float m0, m1, m2, m3;
    unpack4_e4m3_to_f32(unpack_e2m1x4_to_e4m3x4(vp4), e0, e1, e2, e3);
    unpack4_e4m3_to_f32(vms4, m0, m1, m2, m3);
    return pack4_e4m3(e0 * m0 * 0.125f, e1 * m1 * 0.125f, e2 * m2 * 0.125f, e3 * m3 * 0.125f);
}

__device__ __forceinline__ void unpack_tile_pair_cooperative_128(
    SharedKVStagePair& st,
    float (&s_k_scale)[2][kNumPairs][kPageSize],
    float (&s_v_tok_scale)[2][kPageSize],
    const ResolvedPage& pg0,
    const ResolvedPage& pg1,
    const uint2 (&s_ratio_lut)[384],
    int tid_linear) {
    const int tid4  = tid_linear & 3;
    const int pair  = (tid_linear >> 2) & 3;
    const int tok_a = tid_linear >> 4;       // 0..7
    const int tok_b = tok_a + 8;             // 8..15
    const int g_row = tid_linear >> 4;       // 0..7 (channel row d = tid_linear, micro-group g = d >> 4)

    const bool fp4_0 = pg0.active && !pg0.is_fp8;
    const bool fp4_1 = pg1.active && !pg1.is_fp8;
    const bool mask_fp8_v0 = pg0.active && pg0.is_fp8 && (pg0.valid_toks < kPageSize);
    const bool mask_fp8_v1 = pg1.active && pg1.is_fp8 && (pg1.valid_toks < kPageSize);

    uint32_t k0_a_lo = 0u, k0_a_hi = 0u, k0_b_lo = 0u, k0_b_hi = 0u;
    uint32_t k1_a_lo = 0u, k1_a_hi = 0u, k1_b_lo = 0u, k1_b_hi = 0u;
    float sk0_a = 0.0f, sk0_b = 0.0f, sk1_a = 0.0f, sk1_b = 0.0f;
    uint4 uv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 uv1 = make_uint4(0u, 0u, 0u, 0u);

    if (fp4_0) {
        const float k_ps0 = st.kv_ps[0][0];
        if (tok_a < pg0.valid_toks) {
            const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&st.k_ms[0][tok_a * 8 + pair * 2]);
            unpack_dual_k_fp4_branchless(
                k0_a_lo, k0_a_hi, sk0_a, &st.k_buf[0][tok_a * 80 + pair * 16], kms01, k_ps0, s_ratio_lut, tid4);
        }
        if (tok_b < pg0.valid_toks) {
            const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&st.k_ms[0][tok_b * 8 + pair * 2]);
            unpack_dual_k_fp4_branchless(
                k0_b_lo, k0_b_hi, sk0_b, &st.k_buf[0][tok_b * 80 + pair * 16], kms01, k_ps0, s_ratio_lut, tid4);
        }
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&st.v_buf[0][tid_linear * 8]);
        const uint32_t* vm = reinterpret_cast<const uint32_t*>(&st.v_ms[0][g_row * 16]);
        uv0.x = unpack_v4_scaled_e4m3(vp[0], vm[0]);
        uv0.y = unpack_v4_scaled_e4m3(vp[1], vm[1]);
        uv0.z = unpack_v4_scaled_e4m3(vp[2], vm[2]);
        uv0.w = unpack_v4_scaled_e4m3(vp[3], vm[3]);
        if (pg0.valid_toks < kPageSize) {
            uv0.x &= compute_valid_byte_mask(pg0.valid_toks, 0);
            uv0.y &= compute_valid_byte_mask(pg0.valid_toks, 1);
            uv0.z &= compute_valid_byte_mask(pg0.valid_toks, 2);
            uv0.w &= compute_valid_byte_mask(pg0.valid_toks, 3);
        }
        if (tid_linear < kPageSize) {
            s_v_tok_scale[0][tid_linear] = (tid_linear < pg0.valid_toks) ? (8.0f * st.kv_ps[0][1]) : 0.0f;
        }
    } else if (pg0.active) {
        const float* k8s = reinterpret_cast<const float*>(st.k_ms[0]);
        const float* v8s = reinterpret_cast<const float*>(st.v_ms[0]);
        if (tid_linear < 64) {
            const int p_s = tid_linear >> 4;
            const int t_s = tid_linear & 15;
            s_k_scale[0][p_s][t_s] = (t_s < pg0.valid_toks) ? k8s[t_s] : 0.0f;
        }
        if (tid_linear < kPageSize) {
            s_v_tok_scale[0][tid_linear] = (tid_linear < pg0.valid_toks) ? v8s[tid_linear] : 0.0f;
        }
        if (mask_fp8_v0) {
            uv0 = *reinterpret_cast<const uint4*>(&st.v_buf[0][tid_linear * 16]);
            uv0.x &= compute_valid_byte_mask(pg0.valid_toks, 0);
            uv0.y &= compute_valid_byte_mask(pg0.valid_toks, 1);
            uv0.z &= compute_valid_byte_mask(pg0.valid_toks, 2);
            uv0.w &= compute_valid_byte_mask(pg0.valid_toks, 3);
        }
    } else if (tid_linear < kPageSize) {
        s_v_tok_scale[0][tid_linear] = 0.0f;
    }

    if (fp4_1) {
        const float k_ps1 = st.kv_ps[1][0];
        if (tok_a < pg1.valid_toks) {
            const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&st.k_ms[1][tok_a * 8 + pair * 2]);
            unpack_dual_k_fp4_branchless(
                k1_a_lo, k1_a_hi, sk1_a, &st.k_buf[1][tok_a * 80 + pair * 16], kms01, k_ps1, s_ratio_lut, tid4);
        }
        if (tok_b < pg1.valid_toks) {
            const uint16_t kms01 = *reinterpret_cast<const uint16_t*>(&st.k_ms[1][tok_b * 8 + pair * 2]);
            unpack_dual_k_fp4_branchless(
                k1_b_lo, k1_b_hi, sk1_b, &st.k_buf[1][tok_b * 80 + pair * 16], kms01, k_ps1, s_ratio_lut, tid4);
        }
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&st.v_buf[1][tid_linear * 8]);
        const uint32_t* vm = reinterpret_cast<const uint32_t*>(&st.v_ms[1][g_row * 16]);
        uv1.x = unpack_v4_scaled_e4m3(vp[0], vm[0]);
        uv1.y = unpack_v4_scaled_e4m3(vp[1], vm[1]);
        uv1.z = unpack_v4_scaled_e4m3(vp[2], vm[2]);
        uv1.w = unpack_v4_scaled_e4m3(vp[3], vm[3]);
        if (pg1.valid_toks < kPageSize) {
            uv1.x &= compute_valid_byte_mask(pg1.valid_toks, 0);
            uv1.y &= compute_valid_byte_mask(pg1.valid_toks, 1);
            uv1.z &= compute_valid_byte_mask(pg1.valid_toks, 2);
            uv1.w &= compute_valid_byte_mask(pg1.valid_toks, 3);
        }
        if (tid_linear < kPageSize) {
            s_v_tok_scale[1][tid_linear] = (tid_linear < pg1.valid_toks) ? (8.0f * st.kv_ps[1][1]) : 0.0f;
        }
    } else if (pg1.active) {
        const float* k8s = reinterpret_cast<const float*>(st.k_ms[1]);
        const float* v8s = reinterpret_cast<const float*>(st.v_ms[1]);
        if (tid_linear < 64) {
            const int p_s = tid_linear >> 4;
            const int t_s = tid_linear & 15;
            s_k_scale[1][p_s][t_s] = (t_s < pg1.valid_toks) ? k8s[t_s] : 0.0f;
        }
        if (tid_linear < kPageSize) {
            s_v_tok_scale[1][tid_linear] = (tid_linear < pg1.valid_toks) ? v8s[tid_linear] : 0.0f;
        }
        if (mask_fp8_v1) {
            uv1 = *reinterpret_cast<const uint4*>(&st.v_buf[1][tid_linear * 16]);
            uv1.x &= compute_valid_byte_mask(pg1.valid_toks, 0);
            uv1.y &= compute_valid_byte_mask(pg1.valid_toks, 1);
            uv1.z &= compute_valid_byte_mask(pg1.valid_toks, 2);
            uv1.w &= compute_valid_byte_mask(pg1.valid_toks, 3);
        }
    } else if (tid_linear < kPageSize) {
        s_v_tok_scale[1][tid_linear] = 0.0f;
    }

    if (fp4_0 || fp4_1 || mask_fp8_v0 || mask_fp8_v1) {
        __syncthreads();
        if (fp4_0) {
            *reinterpret_cast<uint32_t*>(&st.k_buf[0][tok_a * 144 + pair * 32 + tid4 * 4])      = k0_a_lo;
            *reinterpret_cast<uint32_t*>(&st.k_buf[0][tok_a * 144 + pair * 32 + 16 + tid4 * 4]) = k0_a_hi;
            *reinterpret_cast<uint32_t*>(&st.k_buf[0][tok_b * 144 + pair * 32 + tid4 * 4])      = k0_b_lo;
            *reinterpret_cast<uint32_t*>(&st.k_buf[0][tok_b * 144 + pair * 32 + 16 + tid4 * 4]) = k0_b_hi;
            if (tid4 == 0) {
                s_k_scale[0][pair][tok_a] = sk0_a;
                s_k_scale[0][pair][tok_b] = sk0_b;
            }
            *reinterpret_cast<uint4*>(&st.v_buf[0][tid_linear * 16]) = uv0;
        } else if (mask_fp8_v0) {
            *reinterpret_cast<uint4*>(&st.v_buf[0][tid_linear * 16]) = uv0;
        }
        if (fp4_1) {
            *reinterpret_cast<uint32_t*>(&st.k_buf[1][tok_a * 144 + pair * 32 + tid4 * 4])      = k1_a_lo;
            *reinterpret_cast<uint32_t*>(&st.k_buf[1][tok_a * 144 + pair * 32 + 16 + tid4 * 4]) = k1_a_hi;
            *reinterpret_cast<uint32_t*>(&st.k_buf[1][tok_b * 144 + pair * 32 + tid4 * 4])      = k1_b_lo;
            *reinterpret_cast<uint32_t*>(&st.k_buf[1][tok_b * 144 + pair * 32 + 16 + tid4 * 4]) = k1_b_hi;
            if (tid4 == 0) {
                s_k_scale[1][pair][tok_a] = sk1_a;
                s_k_scale[1][pair][tok_b] = sk1_b;
            }
            *reinterpret_cast<uint4*>(&st.v_buf[1][tid_linear * 16]) = uv1;
        } else if (mask_fp8_v1) {
            *reinterpret_cast<uint4*>(&st.v_buf[1][tid_linear * 16]) = uv1;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void compute_qkt_page_tileq_preunpacked(
    float (&s_out)[kColGroupsPerWarp][4],
    const SharedKVStagePair& st,
    const float (&s_k_scale)[2][kNumPairs][kPageSize],
    int sub,
    const ResolvedPage& pg,
    int base_kv_pos,
    const int (&clim0)[kColGroupsPerWarp],
    const int (&clim1)[kColGroupsPerWarp],
    const uint8_t (&s_Q_fp8)[kTileQCols][144],
    const float (&s_Q_scale)[kTileQCols][kNumPairs],
    int warp_col_base,
    int gid,
    int tid,
    int q0,
    int q1) {
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        s_out[cg][0] = 0.0f;
        s_out[cg][1] = 0.0f;
        s_out[cg][2] = 0.0f;
        s_out[cg][3] = 0.0f;
    }
    if (!pg.active || pg.valid_toks <= 0) {
        #pragma unroll
        for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
            s_out[cg][0] = -INFINITY;
            s_out[cg][1] = -INFINITY;
            s_out[cg][2] = -INFINITY;
            s_out[cg][3] = -INFINITY;
        }
        return;
    }

    const int valid_toks = pg.valid_toks;
    const bool ok0 = (gid < valid_toks);
    const bool ok1 = (gid + 8 < valid_toks);

    #pragma unroll
    for (int pair = 0; pair < kNumPairs; ++pair) {
        const uint32_t a0 = ok0
            ? *reinterpret_cast<const uint32_t*>(&st.k_buf[sub][gid * 144 + pair * 32 + tid * 4])
            : 0u;
        const uint32_t a2 = ok0
            ? *reinterpret_cast<const uint32_t*>(&st.k_buf[sub][gid * 144 + pair * 32 + 16 + tid * 4])
            : 0u;
        const uint32_t a1 = ok1
            ? *reinterpret_cast<const uint32_t*>(&st.k_buf[sub][(gid + 8) * 144 + pair * 32 + tid * 4])
            : 0u;
        const uint32_t a3 = ok1
            ? *reinterpret_cast<const uint32_t*>(&st.k_buf[sub][(gid + 8) * 144 + pair * 32 + 16 + tid * 4])
            : 0u;
        const float sk0 = ok0 ? s_k_scale[sub][pair][gid] : 0.0f;
        const float sk1 = ok1 ? s_k_scale[sub][pair][gid + 8] : 0.0f;

        #pragma unroll
        for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
            const int col_b = warp_col_base + cg * 8 + gid;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[col_b][pair * 32 + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[col_b][pair * 32 + 16 + tid * 4]);

            float d0, d1, d2, d3;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);

            const float sq0 = s_Q_scale[warp_col_base + cg * 8 + q0][pair];
            const float sq1 = s_Q_scale[warp_col_base + cg * 8 + q1][pair];
            s_out[cg][0] += d0 * (sk0 * sq0);
            s_out[cg][1] += d1 * (sk0 * sq1);
            s_out[cg][2] += d2 * (sk1 * sq0);
            s_out[cg][3] += d3 * (sk1 * sq1);
        }
        asm volatile("" ::: "memory");
    }

    const int kv_pos0 = base_kv_pos + gid;
    const int kv_pos1 = base_kv_pos + gid + 8;
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        if (!ok0 || kv_pos0 >= clim0[cg]) s_out[cg][0] = -INFINITY;
        if (!ok0 || kv_pos0 >= clim1[cg]) s_out[cg][1] = -INFINITY;
        if (!ok1 || kv_pos1 >= clim0[cg]) s_out[cg][2] = -INFINITY;
        if (!ok1 || kv_pos1 >= clim1[cg]) s_out[cg][3] = -INFINITY;
    }
}

__device__ __forceinline__ float reduce_page_lse_dual_cg(
    const float (&s_sub)[kColGroupsPerWarp][4]) {
    float best_lse = -INFINITY;
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        float mp0 = fmaxf(s_sub[cg][0], s_sub[cg][2]);
        float mp1 = fmaxf(s_sub[cg][1], s_sub[cg][3]);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, mask));
            mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, mask));
        }
        float lp0 = ((s_sub[cg][0] > -INFINITY && mp0 > -INFINITY) ? __expf(s_sub[cg][0] - mp0) : 0.0f) +
                    ((s_sub[cg][2] > -INFINITY && mp0 > -INFINITY) ? __expf(s_sub[cg][2] - mp0) : 0.0f);
        float lp1 = ((s_sub[cg][1] > -INFINITY && mp1 > -INFINITY) ? __expf(s_sub[cg][1] - mp1) : 0.0f) +
                    ((s_sub[cg][3] > -INFINITY && mp1 > -INFINITY) ? __expf(s_sub[cg][3] - mp1) : 0.0f);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            lp0 += __shfl_xor_sync(0xffffffffu, lp0, mask);
            lp1 += __shfl_xor_sync(0xffffffffu, lp1, mask);
        }
        const float lse0 = (lp0 > 0.0f) ? (mp0 + __logf(lp0)) : -INFINITY;
        const float lse1 = (lp1 > 0.0f) ? (mp1 + __logf(lp1)) : -INFINITY;
        best_lse = fmaxf(best_lse, fmaxf(lse0, lse1));
    }
    best_lse = fmaxf(best_lse, __shfl_xor_sync(0xffffffffu, best_lse, 1));
    best_lse = fmaxf(best_lse, __shfl_xor_sync(0xffffffffu, best_lse, 2));
    return best_lse;
}

template <bool kIsAoSoA = false, bool kTrackPageScores = false, typename PageResolver>
__device__ __forceinline__ void paged_chunk_prefill_core_4warp(
    const __nv_bfloat16* __restrict__ q_req_ptr,
    int64_t q_tok_stride,
    const float* __restrict__ q_smooth,
    PageResolver resolver,
    int full_seq_len,
    int q_len,
    int q_tile_start,
    int valid_q_in_tile,
    size_t req_q_tok_offset,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_req_ptr,
    int64_t out_tok_stride,
    float* __restrict__ lse_req_ptr,
    float* __restrict__ page_max_score_row,
    int split_idx,
    int kv_head,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int causal,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int tid_linear = threadIdx.x;
    const int warp_id    = tid_linear >> 5;
    const int lane       = tid_linear & 31;
    const int gid        = lane >> 2;  // 0..7
    const int tid        = lane & 3;   // 0..3

    const int gqa_ratio   = num_q_heads / num_kv_heads;
    const int active_cols = valid_q_in_tile * gqa_ratio;

    const int past_len = full_seq_len - q_len;
    int cta_max_seq_len = causal ? (past_len + q_tile_start + valid_q_in_tile) : full_seq_len;
    if (cta_max_seq_len > full_seq_len) cta_max_seq_len = full_seq_len;
    if (cta_max_seq_len < 0) cta_max_seq_len = 0;

    const int cta_total_pages = (cta_max_seq_len > 0) ? ((cta_max_seq_len + kPageSize - 1) / kPageSize) : 0;
    const int pages_per_split = (cta_total_pages + num_splits - 1) / num_splits;
    const int pg_start = split_idx * pages_per_split;
    const int pg_end   = (pg_start + pages_per_split < cta_total_pages) ? (pg_start + pages_per_split) : cta_total_pages;

    if (pg_start >= pg_end) {
        if (num_splits == 1) {
            for (int col = warp_id; col < active_cols; col += 4) {
                const int q_local = col / gqa_ratio;
                const int ql      = col % gqa_ratio;
                const int qh      = kv_head * gqa_ratio + ql;
                __nv_bfloat16* dst = out_req_ptr +
                    static_cast<size_t>(q_tile_start + q_local) * static_cast<size_t>(out_tok_stride) + qh * kHeadDim;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    dst[b * 32 + lane] = __float2bfloat16(0.0f);
                }
                if (lse_req_ptr != nullptr && lane == 0) {
                    lse_req_ptr[static_cast<size_t>(q_tile_start + q_local) * num_q_heads + qh] = -INFINITY;
                }
            }
        } else if (warp_id == 0) {
            for (int col = lane; col < active_cols; col += 32) {
                const int q_local = col / gqa_ratio;
                const int ql      = col % gqa_ratio;
                const int qh      = kv_head * gqa_ratio + ql;
                const size_t q_tok_idx = req_q_tok_offset + static_cast<size_t>(q_tile_start + q_local);
                const size_t ml_off = ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * 2;
                partial_ml[ml_off + 0] = -INFINITY;
                partial_ml[ml_off + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint2 s_ratio_lut[384];
    __shared__ SharedTileQStorage smem;

    for (int i = tid_linear; i < 384; i += 128) {
        s_ratio_lut[i] = kExactRatioE2m1Lut[i];
    }

    // Cooperatively load, smooth, H_32-rotate, scale, and FP8-quantize all active query columns
    for (int col = warp_id; col < kTileQCols; col += 4) {
        if (col < active_cols) {
            const int q_local = col / gqa_ratio;
            const int ql      = col % gqa_ratio;
            const int qh      = kv_head * gqa_ratio + ql;
            const __nv_bfloat16* q_src = q_req_ptr +
                static_cast<size_t>(q_tile_start + q_local) * static_cast<size_t>(q_tok_stride) + qh * kHeadDim;
            #pragma unroll
            for (int pair = 0; pair < kNumPairs; ++pair) {
                const int d = pair * 32 + lane;
                float qv = __bfloat162float(q_src[d]);
                if (q_smooth != nullptr) qv *= q_smooth[d];
                if (apply_hadamard_k) qv = hadamard32_lane(qv, lane);
                qv *= softmax_scale;

                float pmax = fabsf(qv);
                #pragma unroll
                for (int mask = 16; mask >= 1; mask >>= 1) {
                    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, mask));
                }
                const float qsc = (pmax > kFp8ScaleSafeMin) ? (pmax / 448.0f) : 1.0f;
                const float inv_qsc = (pmax > kFp8ScaleSafeMin) ? (448.0f / pmax) : 0.0f;
                if (lane == 0) {
                    smem.main.s_Q_scale[col][pair] = qsc;
                }
                smem.main.s_Q_fp8[col][pair * 32 + lane] = f32_to_fp8_e4m3(qv * inv_qsc);
            }
        } else {
            #pragma unroll
            for (int pair = 0; pair < kNumPairs; ++pair) {
                smem.main.s_Q_fp8[col][pair * 32 + lane] = 0u;
            }
            if (lane < kNumPairs) {
                smem.main.s_Q_scale[col][lane] = 0.0f;
            }
        }
    }

    // Zero per-warp s_P once so inactive tail columns never hold uninitialized floats
    for (int i = lane; i < 2 * 8 * 17; i += 32) {
        (&smem.main.s_P[warp_id][0][0][0])[i] = 0.0f;
    }

    const int warp_col_base = warp_id * kColsPerWarp;
    const int q0 = tid * 2 + 0;
    const int q1 = tid * 2 + 1;

    int clim0[kColGroupsPerWarp];
    int clim1[kColGroupsPerWarp];
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        const int c0 = warp_col_base + cg * 8 + q0;
        const int c1 = warp_col_base + cg * 8 + q1;
        if (c0 < active_cols) {
            const int qloc0 = c0 / gqa_ratio;
            const int lim0  = causal ? (past_len + q_tile_start + qloc0 + 1) : full_seq_len;
            clim0[cg] = (lim0 > full_seq_len) ? full_seq_len : ((lim0 > 0) ? lim0 : 0);
        } else {
            clim0[cg] = 0;
        }
        if (c1 < active_cols) {
            const int qloc1 = c1 / gqa_ratio;
            const int lim1  = causal ? (past_len + q_tile_start + qloc1 + 1) : full_seq_len;
            clim1[cg] = (lim1 > full_seq_len) ? full_seq_len : ((lim1 > 0) ? lim1 : 0);
        } else {
            clim1[cg] = 0;
        }
    }

    float m_run0[kColGroupsPerWarp];
    float m_run1[kColGroupsPerWarp];
    float l_run0[kColGroupsPerWarp];
    float l_run1[kColGroupsPerWarp];
    float acc_o[kColGroupsPerWarp][kNumGroups][4];
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        m_run0[cg] = -INFINITY;
        m_run1[cg] = -INFINITY;
        l_run0[cg] = 0.0f;
        l_run1[cg] = 0.0f;
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            acc_o[cg][g][0] = 0.0f;
            acc_o[cg][g][1] = 0.0f;
            acc_o[cg][g][2] = 0.0f;
            acc_o[cg][g][3] = 0.0f;
        }
    }

    __syncthreads();

    const int num_pages_in_split = pg_end - pg_start;
    const int num_tiles = (num_pages_in_split + 1) >> 1;

    auto resolve_tile_pair = [&](int tile_idx, ResolvedPage& p0, ResolvedPage& p1, int& lpg0_out, int& lpg1_out) {
        lpg0_out = pg_start + tile_idx * 2;
        lpg1_out = lpg0_out + 1;
        p0 = resolver(lpg0_out, cta_max_seq_len, cta_total_pages, kv_head, num_kv_heads);
        if (lpg1_out < pg_end) {
            p1 = resolver(lpg1_out, cta_max_seq_len, cta_total_pages, kv_head, num_kv_heads);
        } else {
            p1 = ResolvedPage{0, 0, false, false};
        }
    };

    // Prologue: 3-stage 128-thread cooperative cp.async ring (2 tiles = 64 KV tokens in flight/CTA, 4 tiles/SM)
    ResolvedPage cur_pg0{0, 0, false, false};
    ResolvedPage cur_pg1{0, 0, false, false};
    ResolvedPage pre_pg0{0, 0, false, false};
    ResolvedPage pre_pg1{0, 0, false, false};
    int cur_lpg0 = 0, cur_lpg1 = 0;
    int pre_lpg0 = 0, pre_lpg1 = 0;
    if (num_tiles > 0) {
        resolve_tile_pair(0, cur_pg0, cur_pg1, cur_lpg0, cur_lpg1);
        prefetch_kv_page_cta128_async<kIsAoSoA>(
            smem.main.kv_stages[0], 0, cur_pg0,
            k_fp4_data, k_fp4_mscale, k_fp4_pscale,
            v_fp4_data, v_fp4_mscale, v_fp4_pscale,
            k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
        prefetch_kv_page_cta128_async<kIsAoSoA>(
            smem.main.kv_stages[0], 1, cur_pg1,
            k_fp4_data, k_fp4_mscale, k_fp4_pscale,
            v_fp4_data, v_fp4_mscale, v_fp4_pscale,
            k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
        cp_async_commit();
    }
    if (num_tiles > 1) {
        resolve_tile_pair(1, pre_pg0, pre_pg1, pre_lpg0, pre_lpg1);
        prefetch_kv_page_cta128_async<kIsAoSoA>(
            smem.main.kv_stages[1], 0, pre_pg0,
            k_fp4_data, k_fp4_mscale, k_fp4_pscale,
            v_fp4_data, v_fp4_mscale, v_fp4_pscale,
            k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
        prefetch_kv_page_cta128_async<kIsAoSoA>(
            smem.main.kv_stages[1], 1, pre_pg1,
            k_fp4_data, k_fp4_mscale, k_fp4_pscale,
            v_fp4_data, v_fp4_mscale, v_fp4_pscale,
            k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
        cp_async_commit();
    }

    int cur_stage = 0;
    for (int tile = 0; tile < num_tiles; ++tile) {
        if (tile + 1 < num_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        ResolvedPage fut_pg0{0, 0, false, false};
        ResolvedPage fut_pg1{0, 0, false, false};
        int fut_lpg0 = 0, fut_lpg1 = 0;
        if (tile + 2 < num_tiles) {
            const int nxt_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
            resolve_tile_pair(tile + 2, fut_pg0, fut_pg1, fut_lpg0, fut_lpg1);
            prefetch_kv_page_cta128_async<kIsAoSoA>(
                smem.main.kv_stages[nxt_stage], 0, fut_pg0,
                k_fp4_data, k_fp4_mscale, k_fp4_pscale,
                v_fp4_data, v_fp4_mscale, v_fp4_pscale,
                k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
            prefetch_kv_page_cta128_async<kIsAoSoA>(
                smem.main.kv_stages[nxt_stage], 1, fut_pg1,
                k_fp4_data, k_fp4_mscale, k_fp4_pscale,
                v_fp4_data, v_fp4_mscale, v_fp4_pscale,
                k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale, tid_linear);
            cp_async_commit();
        }

        SharedKVStagePair& st = smem.main.kv_stages[cur_stage];
        unpack_tile_pair_cooperative_128(
            st, smem.main.s_k_scale, smem.main.s_v_tok_scale,
            cur_pg0, cur_pg1, s_ratio_lut, tid_linear);

        // 1. Full K=32, Full N=8 QK^T across both pre-unpacked pages (32 KV tokens x 16 query cols/warp)
        float s_a[kColGroupsPerWarp][4];
        float s_b[kColGroupsPerWarp][4];
        compute_qkt_page_tileq_preunpacked(
            s_a, st, smem.main.s_k_scale, 0, cur_pg0, cur_lpg0 * kPageSize, clim0, clim1,
            smem.main.s_Q_fp8, smem.main.s_Q_scale,
            warp_col_base, gid, tid, q0, q1);
        compute_qkt_page_tileq_preunpacked(
            s_b, st, smem.main.s_k_scale, 1, cur_pg1, cur_lpg1 * kPageSize, clim0, clim1,
            smem.main.s_Q_fp8, smem.main.s_Q_scale,
            warp_col_base, gid, tid, q0, q1);

        if constexpr (kTrackPageScores) {
            if (page_max_score_row != nullptr) {
                if (cur_pg0.active && cur_pg0.valid_toks > 0) {
                    const float pscore0 = reduce_page_lse_dual_cg(s_a);
                    if (lane == 0) atomic_max_f32(&page_max_score_row[cur_lpg0], pscore0);
                }
                if (cur_pg1.active && cur_pg1.valid_toks > 0) {
                    const float pscore1 = reduce_page_lse_dual_cg(s_b);
                    if (lane == 0) atomic_max_f32(&page_max_score_row[cur_lpg1], pscore1);
                }
            }
        }

        // 2. Unified 32-token Online Softmax + warp-local 8x17 s_P transpose into registers
        float p0_cg[kColGroupsPerWarp][4];
        float p1_cg[kColGroupsPerWarp][4];
        #pragma unroll
        for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
            float mp0 = fmaxf(fmaxf(s_a[cg][0], s_a[cg][2]), fmaxf(s_b[cg][0], s_b[cg][2]));
            float mp1 = fmaxf(fmaxf(s_a[cg][1], s_a[cg][3]), fmaxf(s_b[cg][1], s_b[cg][3]));
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, mask));
                mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, mask));
            }

            float m_new0 = m_run0[cg];
            if (mp0 > m_new0) {
                if (m_new0 > -INFINITY) {
                    const float alpha0 = __expf(m_new0 - mp0);
                    l_run0[cg] *= alpha0;
                    #pragma unroll
                    for (int g = 0; g < kNumGroups; ++g) {
                        acc_o[cg][g][0] *= alpha0;
                        acc_o[cg][g][2] *= alpha0;
                    }
                }
                m_new0 = mp0;
            }
            float m_new1 = m_run1[cg];
            if (mp1 > m_new1) {
                if (m_new1 > -INFINITY) {
                    const float alpha1 = __expf(m_new1 - mp1);
                    l_run1[cg] *= alpha1;
                    #pragma unroll
                    for (int g = 0; g < kNumGroups; ++g) {
                        acc_o[cg][g][1] *= alpha1;
                        acc_o[cg][g][3] *= alpha1;
                    }
                }
                m_new1 = mp1;
            }

            const float p0_a = (s_a[cg][0] > -INFINITY && m_new0 > -INFINITY) ? __expf(s_a[cg][0] - m_new0) : 0.0f;
            const float p2_a = (s_a[cg][2] > -INFINITY && m_new0 > -INFINITY) ? __expf(s_a[cg][2] - m_new0) : 0.0f;
            const float p1_a = (s_a[cg][1] > -INFINITY && m_new1 > -INFINITY) ? __expf(s_a[cg][1] - m_new1) : 0.0f;
            const float p3_a = (s_a[cg][3] > -INFINITY && m_new1 > -INFINITY) ? __expf(s_a[cg][3] - m_new1) : 0.0f;

            const float p0_b = (s_b[cg][0] > -INFINITY && m_new0 > -INFINITY) ? __expf(s_b[cg][0] - m_new0) : 0.0f;
            const float p2_b = (s_b[cg][2] > -INFINITY && m_new0 > -INFINITY) ? __expf(s_b[cg][2] - m_new0) : 0.0f;
            const float p1_b = (s_b[cg][1] > -INFINITY && m_new1 > -INFINITY) ? __expf(s_b[cg][1] - m_new1) : 0.0f;
            const float p3_b = (s_b[cg][3] > -INFINITY && m_new1 > -INFINITY) ? __expf(s_b[cg][3] - m_new1) : 0.0f;

            float l_tile0 = (p0_a + p2_a) + (p0_b + p2_b);
            float l_tile1 = (p1_a + p3_a) + (p1_b + p3_b);
            #pragma unroll
            for (int mask = 4; mask <= 16; mask <<= 1) {
                l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, mask);
                l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, mask);
            }
            l_run0[cg] += l_tile0;
            l_run1[cg] += l_tile1;
            m_run0[cg] = m_new0;
            m_run1[cg] = m_new1;

            smem.main.s_P[warp_id][0][q0][gid]     = p0_a;
            smem.main.s_P[warp_id][0][q0][gid + 8] = p2_a;
            smem.main.s_P[warp_id][0][q1][gid]     = p1_a;
            smem.main.s_P[warp_id][0][q1][gid + 8] = p3_a;

            smem.main.s_P[warp_id][1][q0][gid]     = p0_b;
            smem.main.s_P[warp_id][1][q0][gid + 8] = p2_b;
            smem.main.s_P[warp_id][1][q1][gid]     = p1_b;
            smem.main.s_P[warp_id][1][q1][gid + 8] = p3_b;
            __syncwarp();

            const bool q_act_row = (warp_col_base + cg * 8 + gid < active_cols);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                p0_cg[cg][i] = q_act_row ? smem.main.s_P[warp_id][0][gid][tid * 4 + i] : 0.0f;
                p1_cg[cg][i] = q_act_row ? smem.main.s_P[warp_id][1][gid][tid * 4 + i] : 0.0f;
            }
            if (cg + 1 < kColGroupsPerWarp) {
                __syncwarp();
            }
        }

        // 3. Unified Single-Quantize Full-K32 Full-N8 PV across 32 pre-unpacked E4M3 tokens:
        //    Per-token max V normalization makes V scale invariant across g = 0..7 for BOTH FP4 and FP8 pages,
        //    quantizing P * v_tok_scale ONCE per 32 tokens (8x fewer PV quantizations!) before 8 back-to-back MMAs.
        uint32_t b0_cg[kColGroupsPerWarp];
        uint32_t b1_cg[kColGroupsPerWarp];
        float ps0_cg[kColGroupsPerWarp];
        float ps1_cg[kColGroupsPerWarp];
        const float4 vts0 = *reinterpret_cast<const float4*>(&smem.main.s_v_tok_scale[0][tid * 4]);
        const float4 vts1 = *reinterpret_cast<const float4*>(&smem.main.s_v_tok_scale[1][tid * 4]);

        #pragma unroll
        for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
            const bool q_act = (warp_col_base + cg * 8 + gid < active_cols);
            const float w0 = p0_cg[cg][0] * vts0.x;
            const float w1 = p0_cg[cg][1] * vts0.y;
            const float w2 = p0_cg[cg][2] * vts0.z;
            const float w3 = p0_cg[cg][3] * vts0.w;

            const float u0 = p1_cg[cg][0] * vts1.x;
            const float u1 = p1_cg[cg][1] * vts1.y;
            const float u2 = p1_cg[cg][2] * vts1.z;
            const float u3 = p1_cg[cg][3] * vts1.w;

            float rmax = fmaxf(
                fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))),
                fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

            const float p_sc    = (q_act && rmax > kFp8ScaleSafeMin) ? (rmax * (1.0f / 448.0f)) : 0.0f;
            const float inv_psc = (q_act && rmax > kFp8ScaleSafeMin) ? (448.0f * fast_rcp_f32(rmax)) : 0.0f;
            b0_cg[cg]  = q_act ? pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc) : 0u;
            b1_cg[cg]  = (q_act && cur_pg1.active) ? pack4_e4m3(u0 * inv_psc, u1 * inv_psc, u2 * inv_psc, u3 * inv_psc) : 0u;
            ps0_cg[cg] = __shfl_sync(0xffffffffu, p_sc, q0 * 4);
            ps1_cg[cg] = __shfl_sync(0xffffffffu, p_sc, q1 * 4);
        }

        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            const uint32_t a0 = cur_pg0.active ? *reinterpret_cast<const uint32_t*>(&st.v_buf[0][(g * 16 + gid) * 16 + tid * 4]) : 0u;
            const uint32_t a1 = cur_pg0.active ? *reinterpret_cast<const uint32_t*>(&st.v_buf[0][(g * 16 + gid + 8) * 16 + tid * 4]) : 0u;
            const uint32_t a2 = cur_pg1.active ? *reinterpret_cast<const uint32_t*>(&st.v_buf[1][(g * 16 + gid) * 16 + tid * 4]) : 0u;
            const uint32_t a3 = cur_pg1.active ? *reinterpret_cast<const uint32_t*>(&st.v_buf[1][(g * 16 + gid + 8) * 16 + tid * 4]) : 0u;

            #pragma unroll
            for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0_cg[cg], b1_cg[cg]);
                acc_o[cg][g][0] += d0 * ps0_cg[cg];
                acc_o[cg][g][1] += d1 * ps1_cg[cg];
                acc_o[cg][g][2] += d2 * ps0_cg[cg];
                acc_o[cg][g][3] += d3 * ps1_cg[cg];
            }
        }

        cur_pg0  = pre_pg0;
        cur_pg1  = pre_pg1;
        cur_lpg0 = pre_lpg0;
        cur_lpg1 = pre_lpg1;
        pre_pg0  = fut_pg0;
        pre_pg1  = fut_pg1;
        pre_lpg0 = fut_lpg0;
        pre_lpg1 = fut_lpg1;
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    }
    __syncthreads();

    // 4. Warp-local Epilogue: Transpose [gid, g] -> [d = b * 32 + lane] via aliased EpilogueStorage
    #pragma unroll
    for (int cg = 0; cg < kColGroupsPerWarp; ++cg) {
        const int c0 = warp_col_base + cg * 8 + q0;
        const int c1 = warp_col_base + cg * 8 + q1;
        if (c0 < active_cols) {
            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                smem.epilogue.col_o[c0][g * 16 + gid]     = acc_o[cg][g][0];
                smem.epilogue.col_o[c0][g * 16 + gid + 8] = acc_o[cg][g][2];
            }
            if (gid == 0) {
                smem.epilogue.col_m[c0] = m_run0[cg];
                smem.epilogue.col_l[c0] = l_run0[cg];
            }
        }
        if (c1 < active_cols) {
            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                smem.epilogue.col_o[c1][g * 16 + gid]     = acc_o[cg][g][1];
                smem.epilogue.col_o[c1][g * 16 + gid + 8] = acc_o[cg][g][3];
            }
            if (gid == 0) {
                smem.epilogue.col_m[c1] = m_run1[cg];
                smem.epilogue.col_l[c1] = l_run1[cg];
            }
        }
    }
    __syncwarp();

    for (int j = 0; j < kColsPerWarp; ++j) {
        const int col = warp_col_base + j;
        if (col >= active_cols) break;

        const int q_local = col / gqa_ratio;
        const int ql      = col % gqa_ratio;
        const int qh      = kv_head * gqa_ratio + ql;
        const float m_acc = smem.epilogue.col_m[col];
        const float l_acc = smem.epilogue.col_l[col];

        if (num_splits == 1) {
            const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
            __nv_bfloat16* dst = out_req_ptr +
                static_cast<size_t>(q_tile_start + q_local) * static_cast<size_t>(out_tok_stride) + qh * kHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float val = smem.epilogue.col_o[col][b * 32 + lane] * inv_l;
                if (apply_hadamard_v) {
                    val = hadamard32_lane(val, lane);
                }
                dst[b * 32 + lane] = __float2bfloat16(val);
            }
            if (lse_req_ptr != nullptr && lane == 0) {
                lse_req_ptr[static_cast<size_t>(q_tile_start + q_local) * num_q_heads + qh] =
                    (l_acc > 0.0f) ? (m_acc + logf(l_acc)) : -INFINITY;
            }
        } else {
            const size_t q_tok_idx = req_q_tok_offset + static_cast<size_t>(q_tile_start + q_local);
            float* po_out = partial_o + ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * kHeadDim;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                po_out[b * 32 + lane] = smem.epilogue.col_o[col][b * 32 + lane];
            }
            if (lane == 0) {
                const size_t ml_off = ((q_tok_idx * num_q_heads + qh) * num_splits + split_idx) * 2;
                partial_ml[ml_off + 0] = m_acc;
                partial_ml[ml_off + 1] = l_acc;
            }
        }
    }
}

template <bool kTrackPageScores>
__global__ void __launch_bounds__(128, 2) paged_chunk_prefill_fp4_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const float* __restrict__ q_smooth,
    const uint32_t* __restrict__ block_table_vpt,
    const int32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ lse_out,
    float* __restrict__ page_max_score_out,
    int q_len,
    int q_per_cta,
    int num_q_tiles_per_seq,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    int causal,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int split_idx  = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int z_idx      = blockIdx.z;
    const int batch_idx  = z_idx / num_q_tiles_per_seq;
    const int q_tile_idx = z_idx % num_q_tiles_per_seq;

    const int q_tile_start = q_tile_idx * q_per_cta;
    if (q_tile_start >= q_len) return;
    const int valid_q = (q_tile_start + q_per_cta <= q_len) ? q_per_cta : (q_len - q_tile_start);

    const int full_seq_len = seq_lens[batch_idx];
    const uint32_t* bt_row = block_table_vpt + static_cast<size_t>(batch_idx) * max_pages_per_seq;

    auto resolver = [bt_row](int logical_pg, int max_seq_l, int /*total_pgs*/, int kvh, int nkvh) -> ResolvedPage {
        const uint32_t vpt = bt_row[logical_pg];
        if ((vpt & kVptFocalSkipBit) != 0u) {
            return ResolvedPage{0, 0, false, false};
        }
        const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
        const uint32_t phys_pg = (vpt & kVptPhysMask);
        const int rem = max_seq_l - logical_pg * kPageSize;
        const int valid = (rem < kPageSize) ? ((rem > 0) ? rem : 0) : kPageSize;
        return ResolvedPage{
            static_cast<size_t>(phys_pg) * nkvh + kvh,
            valid,
            is_fp8,
            valid > 0
        };
    };

    const int64_t tok_stride = static_cast<int64_t>(num_q_heads) * kHeadDim;
    const size_t req_q_tok_offset = static_cast<size_t>(batch_idx) * static_cast<size_t>(q_len);
    const __nv_bfloat16* q_req_ptr = q_bf16 + req_q_tok_offset * static_cast<size_t>(tok_stride);
    __nv_bfloat16* out_req_ptr = (out_bf16 != nullptr)
        ? (out_bf16 + req_q_tok_offset * static_cast<size_t>(tok_stride))
        : nullptr;
    float* lse_req_ptr = (lse_out != nullptr)
        ? (lse_out + req_q_tok_offset * static_cast<size_t>(num_q_heads))
        : nullptr;
    float* score_row = (page_max_score_out != nullptr)
        ? (page_max_score_out + static_cast<size_t>(batch_idx) * max_pages_per_seq)
        : nullptr;

    paged_chunk_prefill_core_4warp<false, kTrackPageScores>(
        q_req_ptr, tok_stride, q_smooth, resolver,
        full_seq_len, q_len, q_tile_start, valid_q, req_q_tok_offset,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        partial_o, partial_ml,
        out_req_ptr, tok_stride, lse_req_ptr, score_row,
        split_idx, kv_head, num_q_heads, num_kv_heads, num_splits,
        causal, softmax_scale, apply_hadamard_k, apply_hadamard_v);
}

__global__ void __launch_bounds__(128, 2) vllm_paged_chunk_prefill_aosoa_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    int64_t q_tok_stride,
    const float* __restrict__ q_smooth,
    const int32_t* __restrict__ block_table,
    int block_table_stride,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const uint8_t* __restrict__ kv_cache_aosoa,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    const int32_t* __restrict__ fp8_ring_owner,
    const uint32_t* __restrict__ fp8_ring_cookie,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t out_tok_stride,
    int num_reqs,
    int q_per_cta,
    int max_q_tiles_per_req,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int split_idx  = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int z_idx      = blockIdx.z;
    const int req_idx    = z_idx / max_q_tiles_per_req;
    const int q_tile_idx = z_idx % max_q_tiles_per_req;
    if (req_idx >= num_reqs) return;

    const int q_start = query_start_loc[req_idx];
    const int q_end   = query_start_loc[req_idx + 1];
    const int q_len   = q_end - q_start;
    const int q_tile_start = q_tile_idx * q_per_cta;
    if (q_len <= 0 || q_tile_start >= q_len) return;
    const int valid_q = (q_tile_start + q_per_cta <= q_len) ? q_per_cta : (q_len - q_tile_start);

    const int full_seq_len = seq_lens[req_idx];
    const int32_t* bt_row = block_table + static_cast<size_t>(req_idx) * block_table_stride;
    const int full_total_pages = (full_seq_len + kPageSize - 1) >> 4;
    const uint32_t root_blk = (full_seq_len > 0) ? (static_cast<uint32_t>(bt_row[0]) & kVptPhysMask) : 0u;

    const uint8_t* k_fp4_d  = kv_cache_aosoa + 0;
    const uint8_t* v_fp4_d  = kv_cache_aosoa + 1024;
    const uint8_t* k_fp4_ms = kv_cache_aosoa + 2048;
    const uint8_t* v_fp4_ms = kv_cache_aosoa + 2176;
    const float*   k_fp4_ps = reinterpret_cast<const float*>(kv_cache_aosoa + 2304);
    const float*   v_fp4_ps = reinterpret_cast<const float*>(kv_cache_aosoa + 2308);
    const uint32_t* cookie_base = reinterpret_cast<const uint32_t*>(kv_cache_aosoa + 2312);
    constexpr size_t kCookieStride = kFp4VllmBlockHeadBytes / sizeof(uint32_t);

    auto resolver = [=](int logical_pg, int max_seq_l, int /*causal_pgs*/, int kvh, int nkvh) -> ResolvedPage {
        const uint32_t raw_blk = static_cast<uint32_t>(bt_row[logical_pg]);
        if ((raw_blk & kVptFocalSkipBit) != 0u) {
            return ResolvedPage{0, 0, false, false};
        }
        const uint32_t blk = raw_blk & kVptPhysMask;
        const int rem_causal = max_seq_l - logical_pg * kPageSize;
        const int valid_causal = (rem_causal < kPageSize) ? ((rem_causal > 0) ? rem_causal : 0) : kPageSize;
        if (valid_causal <= 0) {
            return ResolvedPage{0, 0, false, false};
        }

        const size_t ph_fp4 = static_cast<size_t>(blk) * nkvh + kvh;
        if (num_fp8_rings > 0 && fp8_ring_owner != nullptr && fp8_ring_cookie != nullptr &&
            (logical_pg == 0 || logical_pg >= full_total_pages - 3)) {
            const uint32_t ring_id = root_blk & static_cast<uint32_t>(num_fp8_rings - 1);
            const uint32_t fp8_pg = (logical_pg == 0)
                ? (ring_id * 4u)
                : (ring_id * 4u + 1u + static_cast<uint32_t>((logical_pg - 1) % 3));
            const size_t ph_fp8 = static_cast<size_t>(fp8_pg) * nkvh + kvh;
            const int rem_full = full_seq_len - logical_pg * kPageSize;
            const int valid_full = (rem_full < kPageSize) ? ((rem_full > 0) ? rem_full : 0) : kPageSize;
            const int32_t expected_tag = static_cast<int32_t>((blk << 5) | (valid_full & 0x1F));
            const uint32_t blk_cookie = cookie_base[ph_fp4 * kCookieStride];
            if (blk_cookie != 0u &&
                fp8_ring_owner[ph_fp8] == expected_tag &&
                fp8_ring_cookie[ph_fp8] == blk_cookie) {
                return ResolvedPage{ph_fp8, valid_causal, true, true};
            }
        }

        return ResolvedPage{ph_fp4, valid_causal, false, true};
    };

    const __nv_bfloat16* q_req_ptr = q_bf16 + static_cast<size_t>(q_start) * static_cast<size_t>(q_tok_stride);
    __nv_bfloat16* out_req_ptr = (out_bf16 != nullptr)
        ? (out_bf16 + static_cast<size_t>(q_start) * static_cast<size_t>(out_tok_stride))
        : nullptr;

    paged_chunk_prefill_core_4warp<true, false>(
        q_req_ptr, q_tok_stride, q_smooth, resolver,
        full_seq_len, q_len, q_tile_start, valid_q, static_cast<size_t>(q_start),
        k_fp4_d, k_fp4_ms, k_fp4_ps,
        v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        partial_o, partial_ml,
        out_req_ptr, out_tok_stride, nullptr, nullptr,
        split_idx, kv_head, num_q_heads, num_kv_heads, num_splits,
        /*causal=*/1, softmax_scale, apply_hadamard_k, apply_hadamard_v);
}

inline void configure_decode_smem_carveout_once() {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetAttribute(
            paged_decode_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaFuncSetAttribute(
            vllm_paged_attention_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaFuncSetAttribute(
            vllm_paged_attention_aosoa_splitk_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaFuncSetAttribute(
            paged_chunk_prefill_fp4_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaFuncSetAttribute(
            paged_chunk_prefill_fp4_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaFuncSetAttribute(
            vllm_paged_chunk_prefill_aosoa_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100);
        (void)cudaGetLastError();
        configured = true;
    }
}

}  // namespace sm89_fp4kv

// -----------------------------------------------------------------------------
// C ABI Entry Points
// -----------------------------------------------------------------------------
extern "C" {

int sm89_write_kv_paged_bf16(
    const void* k_bf16,
    const void* v_bf16,
    const float* k_smooth_inv,
    const uint32_t* token_vpt,
    const int32_t* token_slot_in_pg,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int num_tokens,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    int full_pages_mode,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_kv_heads <= 0) return 0;

    if (full_pages_mode) {
        if ((num_tokens % sm89_fp4kv::kPageSize) != 0) return -1;
        const int num_full_pages = num_tokens / sm89_fp4kv::kPageSize;
        dim3 grid(num_full_pages, num_kv_heads);
        sm89_fp4kv::write_kv_full_pages_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            k_smooth_inv,
            token_vpt,
            static_cast<uint8_t*>(k_fp4_data),
            static_cast<uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<uint8_t*>(v_fp4_data),
            static_cast<uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<uint8_t*>(v_fp8_data),
            v_fp8_scale,
            num_kv_heads,
            apply_hadamard_k,
            apply_hadamard_v);
    } else {
        dim3 grid(num_tokens, num_kv_heads);
        sm89_fp4kv::write_kv_pages_grouped_kernel<<<grid, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            k_smooth_inv,
            token_vpt,
            token_slot_in_pg,
            static_cast<uint8_t*>(k_fp4_data),
            static_cast<uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<uint8_t*>(v_fp4_data),
            static_cast<uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<uint8_t*>(v_fp8_data),
            v_fp8_scale,
            num_tokens,
            num_kv_heads,
            apply_hadamard_k,
            apply_hadamard_v);
    }
    return static_cast<int>(cudaGetLastError());
}

int sm89_append_decode_kv_batch_bf16(
    const void* k_bf16,
    const void* v_bf16,
    const float* k_smooth_inv,
    const uint32_t* block_table_vpt,
    const int32_t* seq_lens,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int batch_size,
    int num_kv_heads,
    int max_pages_per_seq,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (batch_size <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(batch_size, num_kv_heads);
    sm89_fp4kv::append_decode_kv_batch_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        k_smooth_inv,
        block_table_vpt,
        seq_lens,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<uint8_t*>(v_fp8_data),
        v_fp8_scale,
        num_kv_heads,
        max_pages_per_seq,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_demote_fp8_pages_to_fp4(
    const uint32_t* src_fp8_phys_pages,
    const uint32_t* dst_fp4_phys_pages,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    int num_demote_pages,
    int num_kv_heads,
    cudaStream_t stream) {
    if (num_demote_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_demote_pages, num_kv_heads);
    sm89_fp4kv::demote_fp8_pages_to_fp4_kernel<<<grid, 128, 0, stream>>>(
        src_fp8_phys_pages,
        dst_fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

int sm89_paged_decode_attention_lse_bf16(
    const void* q_bf16,
    const float* q_smooth,
    const uint32_t* block_table_vpt,
    const int32_t* seq_lens,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    float* lse_out,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) return -1;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kMaxGqaRatio || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }

    sm89_fp4kv::configure_decode_smem_carveout_once();

    dim3 grid1(num_splits, num_kv_heads, batch_size);
    sm89_fp4kv::paged_decode_splitk_kernel<<<grid1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        q_smooth,
        block_table_vpt,
        seq_lens,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        workspace_partial_o,
        workspace_partial_ml,
        static_cast<__nv_bfloat16*>(out_bf16),
        (num_splits == 1) ? lse_out : nullptr,
        num_q_heads,
        num_kv_heads,
        max_pages_per_seq,
        num_splits,
        softmax_scale,
        apply_hadamard_k,
        apply_hadamard_v);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (num_splits > 1) {
        dim3 grid2(num_q_heads, batch_size);
        sm89_fp4kv::paged_decode_reduce_strided_kernel<<<grid2, 32, 0, stream>>>(
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            static_cast<int64_t>(num_q_heads) * sm89_fp4kv::kHeadDim,
            lse_out,
            num_q_heads,
            num_splits,
            apply_hadamard_v);
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

int sm89_paged_decode_attention_bf16(
    const void* q_bf16,
    const float* q_smooth,
    const uint32_t* block_table_vpt,
    const int32_t* seq_lens,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    return sm89_paged_decode_attention_lse_bf16(
        q_bf16, q_smooth, block_table_vpt, seq_lens,
        k_fp4_data, k_fp4_mscale, k_fp4_pscale,
        v_fp4_data, v_fp4_mscale, v_fp4_pscale,
        k_fp8_data, k_fp8_scale, v_fp8_data, v_fp8_scale,
        workspace_partial_o, workspace_partial_ml,
        out_bf16, nullptr,
        batch_size, num_q_heads, num_kv_heads, max_pages_per_seq,
        num_splits, softmax_scale, apply_hadamard_k, apply_hadamard_v, stream);
}

int sm89_vllm_reshape_and_cache_bf16(
    const void* k_bf16,
    int64_t k_tok_stride,
    const void* v_bf16,
    int64_t v_tok_stride,
    const float* k_smooth_inv,
    const int64_t* slot_mapping,
    const int32_t* query_start_loc,
    const int32_t* seq_lens,
    const int32_t* block_table,
    int block_table_stride,
    int num_reqs,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int32_t* fp8_ring_owner,
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_kv_heads <= 0) return 0;
    if (num_fp8_rings > 0 && (num_fp8_rings & (num_fp8_rings - 1)) != 0) return -3;

    dim3 grid(num_tokens, num_kv_heads);
    sm89_fp4kv::vllm_reshape_and_cache_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        k_tok_stride,
        static_cast<const __nv_bfloat16*>(v_bf16),
        v_tok_stride,
        k_smooth_inv,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_table_stride,
        num_reqs,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<uint8_t*>(v_fp8_data),
        v_fp8_scale,
        fp8_ring_owner,
        num_tokens,
        num_kv_heads,
        num_fp8_rings,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_vllm_paged_attention_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,
    const float* q_smooth,
    const int32_t* block_table,
    int block_table_stride,
    const int32_t* seq_lens,
    const int32_t* query_start_loc,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int64_t out_tok_stride,
    int num_query_tokens,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_query_tokens <= 0 || num_reqs <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) {
        return 0;
    }
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kMaxGqaRatio || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }
    if (num_fp8_rings > 0 && (num_fp8_rings & (num_fp8_rings - 1)) != 0) {
        return -3;
    }

    sm89_fp4kv::configure_decode_smem_carveout_once();

    dim3 grid1(num_splits, num_kv_heads, num_query_tokens);
    sm89_fp4kv::vllm_paged_attention_splitk_kernel<<<grid1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        q_tok_stride,
        q_smooth,
        block_table,
        block_table_stride,
        seq_lens,
        query_start_loc,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        fp8_ring_owner,
        workspace_partial_o,
        workspace_partial_ml,
        static_cast<__nv_bfloat16*>(out_bf16),
        out_tok_stride,
        num_reqs,
        num_q_heads,
        num_kv_heads,
        num_splits,
        num_fp8_rings,
        softmax_scale,
        apply_hadamard_k,
        apply_hadamard_v);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (num_splits > 1) {
        dim3 grid2(num_q_heads, num_query_tokens);
        sm89_fp4kv::paged_decode_reduce_strided_kernel<<<grid2, 32, 0, stream>>>(
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            out_tok_stride,
            nullptr,
            num_q_heads,
            num_splits,
            apply_hadamard_v);
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

int sm89_pd_pack_pages(
    const uint32_t* src_vpt_pages,
    const int64_t* page_wire_offsets,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    uint8_t* wire_buffer,
    int num_pages,
    int num_kv_heads,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_pages, num_kv_heads);
    sm89_fp4kv::pd_pack_pages_kernel<<<grid, 128, 0, stream>>>(
        src_vpt_pages,
        page_wire_offsets,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        wire_buffer,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

int sm89_pd_unpack_pages(
    const uint8_t* wire_buffer,
    const uint32_t* dst_vpt_pages,
    const int64_t* page_wire_offsets,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int num_pages,
    int num_kv_heads,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_pages, num_kv_heads);
    sm89_fp4kv::pd_unpack_pages_kernel<<<grid, 128, 0, stream>>>(
        wire_buffer,
        dst_vpt_pages,
        page_wire_offsets,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<uint8_t*>(v_fp8_data),
        v_fp8_scale,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

int sm89_vllm_reshape_and_cache_aosoa_bf16(
    const void* k_bf16,
    int64_t k_tok_stride,
    const void* v_bf16,
    int64_t v_tok_stride,
    const float* k_smooth_inv,
    const int64_t* slot_mapping,
    const int32_t* query_start_loc,
    const int32_t* seq_lens,
    const int32_t* block_table,
    int block_table_stride,
    int num_reqs,
    void* kv_cache_aosoa,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int32_t* fp8_ring_owner,
    uint32_t* fp8_ring_cookie,
    uint32_t* ring_epoch_counter,
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_kv_heads <= 0) return 0;
    if (num_fp8_rings > 0 && (num_fp8_rings & (num_fp8_rings - 1)) != 0) return -3;
    if ((reinterpret_cast<uintptr_t>(kv_cache_aosoa) & 15u) != 0u) return -4;

    dim3 grid(num_tokens, num_kv_heads);
    sm89_fp4kv::vllm_reshape_and_cache_aosoa_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        k_tok_stride,
        static_cast<const __nv_bfloat16*>(v_bf16),
        v_tok_stride,
        k_smooth_inv,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_table_stride,
        num_reqs,
        static_cast<uint8_t*>(kv_cache_aosoa),
        static_cast<uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<uint8_t*>(v_fp8_data),
        v_fp8_scale,
        fp8_ring_owner,
        fp8_ring_cookie,
        ring_epoch_counter,
        num_tokens,
        num_kv_heads,
        num_fp8_rings,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_vllm_paged_attention_aosoa_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,
    const float* q_smooth,
    const int32_t* block_table,
    int block_table_stride,
    const int32_t* seq_lens,
    const int32_t* query_start_loc,
    const void* kv_cache_aosoa,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,
    const uint32_t* fp8_ring_cookie,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int64_t out_tok_stride,
    int num_query_tokens,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_query_tokens <= 0 || num_reqs <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) {
        return 0;
    }
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kMaxGqaRatio || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }
    if (num_fp8_rings > 0 && (num_fp8_rings & (num_fp8_rings - 1)) != 0) {
        return -3;
    }
    if ((reinterpret_cast<uintptr_t>(kv_cache_aosoa) & 15u) != 0u) {
        return -4;
    }

    sm89_fp4kv::configure_decode_smem_carveout_once();

    dim3 grid1(num_splits, num_kv_heads, num_query_tokens);
    sm89_fp4kv::vllm_paged_attention_aosoa_splitk_kernel<<<grid1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        q_tok_stride,
        q_smooth,
        block_table,
        block_table_stride,
        seq_lens,
        query_start_loc,
        static_cast<const uint8_t*>(kv_cache_aosoa),
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        fp8_ring_owner,
        fp8_ring_cookie,
        workspace_partial_o,
        workspace_partial_ml,
        static_cast<__nv_bfloat16*>(out_bf16),
        out_tok_stride,
        num_reqs,
        num_q_heads,
        num_kv_heads,
        num_splits,
        num_fp8_rings,
        softmax_scale,
        apply_hadamard_k,
        apply_hadamard_v);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (num_splits > 1) {
        dim3 grid2(num_q_heads, num_query_tokens);
        sm89_fp4kv::paged_decode_reduce_strided_kernel<<<grid2, 32, 0, stream>>>(
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            out_tok_stride,
            nullptr,
            num_q_heads,
            num_splits,
            apply_hadamard_v);
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

int sm89_encode_voronoi_residual_pages(
    const void* k_bf16,
    const void* v_bf16,
    const float* k_smooth_inv,
    const uint32_t* fp4_phys_pages,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    uint8_t* residual_u8_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    const int total_ph = num_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::encode_voronoi_residual_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        k_smooth_inv,
        fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        residual_u8_out,
        num_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_reconstruct_voronoi_residual_pages(
    const uint32_t* fp4_phys_pages,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const uint8_t* residual_u8_in,
    const float* q_smooth,
    void* k_bf16_out,
    void* v_bf16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    const int total_ph = num_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::reconstruct_voronoi_residual_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        residual_u8_in,
        q_smooth,
        static_cast<__nv_bfloat16*>(k_bf16_out),
        static_cast<__nv_bfloat16*>(v_bf16_out),
        num_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_count_bitexact_sentinel_escapes(
    const void* k_bf16,
    const void* v_bf16,
    const float* q_smooth,
    const uint32_t* fp4_phys_pages,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    int32_t* ph_esc_offsets,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_kv_heads <= 0 || num_pages < 0) return -1;
    const int total_ph = num_pages * num_kv_heads;
    if (total_ph > 0) {
        const int num_ctas = (total_ph + 3) / 4;
        sm89_fp4kv::count_bitexact_sentinel_escapes_kernel<<<num_ctas, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            q_smooth,
            fp4_phys_pages,
            static_cast<const uint8_t*>(k_fp4_data),
            static_cast<const uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<const uint8_t*>(v_fp4_data),
            static_cast<const uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            ph_esc_offsets,
            num_pages,
            num_kv_heads,
            apply_hadamard_k,
            apply_hadamard_v);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    sm89_fp4kv::exclusive_scan_i32_single_cta_kernel<<<1, 1024, 0, stream>>>(ph_esc_offsets, total_ph);
    return static_cast<int>(cudaGetLastError());
}

int sm89_encode_bitexact_sentinel_pages(
    const void* k_bf16,
    const void* v_bf16,
    const float* q_smooth,
    const uint32_t* fp4_phys_pages,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int32_t* ph_esc_offsets,
    int8_t* stream_i8_out,
    uint16_t* escape_u16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    const int total_ph = num_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::encode_bitexact_sentinel_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        q_smooth,
        fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        ph_esc_offsets,
        stream_i8_out,
        escape_u16_out,
        num_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_reconstruct_bitexact_sentinel_pages(
    const uint32_t* fp4_phys_pages,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int8_t* stream_i8_in,
    const uint16_t* escape_u16_in,
    const int32_t* ph_esc_offsets,
    const float* q_smooth,
    void* k_bf16_out,
    void* v_bf16_out,
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    const int total_ph = num_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::reconstruct_bitexact_sentinel_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        stream_i8_in,
        escape_u16_in,
        ph_esc_offsets,
        q_smooth,
        static_cast<__nv_bfloat16*>(k_bf16_out),
        static_cast<__nv_bfloat16*>(v_bf16_out),
        num_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_paged_chunk_prefill_fp4_bf16(
    const void* q_bf16,
    const float* q_smooth,
    const uint32_t* block_table_vpt,
    const int32_t* seq_lens,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    float* lse_out,
    float* page_max_score_out,
    int batch_size,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    int causal,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (batch_size <= 0 || q_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) return -1;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kTileQCols || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }
    if (num_splits > 1 && (workspace_partial_o == nullptr || workspace_partial_ml == nullptr)) {
        return -5;
    }

    sm89_fp4kv::configure_decode_smem_carveout_once();

    const int q_per_cta = sm89_fp4kv::kTileQCols / gqa_ratio;
    const int num_q_tiles_per_seq = (q_len + q_per_cta - 1) / q_per_cta;
    dim3 grid1(num_splits, num_kv_heads, batch_size * num_q_tiles_per_seq);

    if (page_max_score_out != nullptr) {
        sm89_fp4kv::paged_chunk_prefill_fp4_kernel<true><<<grid1, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            q_smooth,
            block_table_vpt,
            seq_lens,
            static_cast<const uint8_t*>(k_fp4_data),
            static_cast<const uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<const uint8_t*>(v_fp4_data),
            static_cast<const uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<const uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<const uint8_t*>(v_fp8_data),
            v_fp8_scale,
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            (num_splits == 1) ? lse_out : nullptr,
            page_max_score_out,
            q_len,
            q_per_cta,
            num_q_tiles_per_seq,
            num_q_heads,
            num_kv_heads,
            max_pages_per_seq,
            num_splits,
            causal,
            softmax_scale,
            apply_hadamard_k,
            apply_hadamard_v);
    } else {
        sm89_fp4kv::paged_chunk_prefill_fp4_kernel<false><<<grid1, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_bf16),
            q_smooth,
            block_table_vpt,
            seq_lens,
            static_cast<const uint8_t*>(k_fp4_data),
            static_cast<const uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<const uint8_t*>(v_fp4_data),
            static_cast<const uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<const uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<const uint8_t*>(v_fp8_data),
            v_fp8_scale,
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            (num_splits == 1) ? lse_out : nullptr,
            nullptr,
            q_len,
            q_per_cta,
            num_q_tiles_per_seq,
            num_q_heads,
            num_kv_heads,
            max_pages_per_seq,
            num_splits,
            causal,
            softmax_scale,
            apply_hadamard_k,
            apply_hadamard_v);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (num_splits > 1) {
        dim3 grid2(num_q_heads, batch_size * q_len);
        sm89_fp4kv::paged_decode_reduce_strided_kernel<<<grid2, 32, 0, stream>>>(
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            static_cast<int64_t>(num_q_heads) * sm89_fp4kv::kHeadDim,
            lse_out,
            num_q_heads,
            num_splits,
            apply_hadamard_v);
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

int sm89_vllm_paged_chunk_prefill_aosoa_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,
    const float* q_smooth,
    const int32_t* block_table,
    int block_table_stride,
    const int32_t* seq_lens,
    const int32_t* query_start_loc,
    const void* kv_cache_aosoa,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,
    const uint32_t* fp8_ring_cookie,
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int64_t out_tok_stride,
    int num_query_tokens,
    int num_reqs,
    int max_query_len,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_query_tokens <= 0 || num_reqs <= 0 || max_query_len <= 0 ||
        num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) {
        return 0;
    }
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kTileQCols || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }
    if (num_fp8_rings > 0 && (num_fp8_rings & (num_fp8_rings - 1)) != 0) {
        return -3;
    }
    if ((reinterpret_cast<uintptr_t>(kv_cache_aosoa) & 15u) != 0u || query_start_loc == nullptr) {
        return -4;
    }
    if (num_splits > 1 && (workspace_partial_o == nullptr || workspace_partial_ml == nullptr)) {
        return -5;
    }

    sm89_fp4kv::configure_decode_smem_carveout_once();

    const int q_per_cta = sm89_fp4kv::kTileQCols / gqa_ratio;
    const int max_q_tiles_per_req = (max_query_len + q_per_cta - 1) / q_per_cta;
    dim3 grid1(num_splits, num_kv_heads, num_reqs * max_q_tiles_per_req);

    sm89_fp4kv::vllm_paged_chunk_prefill_aosoa_kernel<<<grid1, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        q_tok_stride,
        q_smooth,
        block_table,
        block_table_stride,
        seq_lens,
        query_start_loc,
        static_cast<const uint8_t*>(kv_cache_aosoa),
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        fp8_ring_owner,
        fp8_ring_cookie,
        workspace_partial_o,
        workspace_partial_ml,
        static_cast<__nv_bfloat16*>(out_bf16),
        out_tok_stride,
        num_reqs,
        q_per_cta,
        max_q_tiles_per_req,
        num_q_heads,
        num_kv_heads,
        num_splits,
        num_fp8_rings,
        softmax_scale,
        apply_hadamard_k,
        apply_hadamard_v);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    if (num_splits > 1) {
        dim3 grid2(num_q_heads, num_query_tokens);
        sm89_fp4kv::paged_decode_reduce_strided_kernel<<<grid2, 32, 0, stream>>>(
            workspace_partial_o,
            workspace_partial_ml,
            static_cast<__nv_bfloat16*>(out_bf16),
            out_tok_stride,
            nullptr,
            num_q_heads,
            num_splits,
            apply_hadamard_v);
        err = cudaGetLastError();
    }
    return static_cast<int>(err);
}

int sm89_reconstruct_voronoi_focal_pages(
    const uint32_t* focal_fp4_phys_pages,
    const int32_t* focal_residual_slots,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const uint8_t* residual_u8_pool,
    const float* q_smooth,
    void* k_bf16_out,
    void* v_bf16_out,
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_focal_pages <= 0 || num_kv_heads <= 0) return 0;
    const uint8_t* pool_dev = sm89_fp4kv::resolve_uva_device_ptr(residual_u8_pool);
    const int total_ph = num_focal_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::reconstruct_voronoi_focal_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        focal_fp4_phys_pages,
        focal_residual_slots,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        pool_dev,
        q_smooth,
        static_cast<__nv_bfloat16*>(k_bf16_out),
        static_cast<__nv_bfloat16*>(v_bf16_out),
        num_focal_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_reconstruct_bitexact_focal_pages(
    const uint32_t* focal_fp4_phys_pages,
    const int32_t* focal_residual_slots,
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int8_t* stream_i8_pool,
    const uint16_t* escape_u16_pool,
    const int32_t* ph_esc_offsets_pool,
    const float* q_smooth,
    void* k_bf16_out,
    void* v_bf16_out,
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (num_focal_pages <= 0 || num_kv_heads <= 0) return 0;
    const int8_t* i8_dev     = sm89_fp4kv::resolve_uva_device_ptr(stream_i8_pool);
    const uint16_t* esc_dev  = sm89_fp4kv::resolve_uva_device_ptr(escape_u16_pool);
    const int32_t* offs_dev  = sm89_fp4kv::resolve_uva_device_ptr(ph_esc_offsets_pool);
    const int total_ph = num_focal_pages * num_kv_heads;
    const int num_ctas = (total_ph + 3) / 4;
    sm89_fp4kv::reconstruct_bitexact_focal_pages_kernel<<<num_ctas, 128, 0, stream>>>(
        focal_fp4_phys_pages,
        focal_residual_slots,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        i8_dev,
        esc_dev,
        offs_dev,
        q_smooth,
        static_cast<__nv_bfloat16*>(k_bf16_out),
        static_cast<__nv_bfloat16*>(v_bf16_out),
        num_focal_pages,
        num_kv_heads,
        apply_hadamard_k,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
