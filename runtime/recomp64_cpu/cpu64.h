/*
 * cpu64.h: the machine model the x86-64 lifter (tools/lift/lift64_cpu.py, generate64.py) emits against.
 *
 * Portable C, so the same header serves difftest64.py on the host (x86-64, compared against the real CPU) and the
 * ARM64 build of a port. Guest addresses are 64-bit values; a memory access turns one into a host pointer through
 * recomp_guest_base, which the host sets once. GVA(a) is a guest address written as a constant.
 *
 * Helpers the emitted code calls: the register and flag rules of x86-64 (32-bit writes zero-extend, 8/16-bit writes
 * keep the rest, flags as in the SDM), the SSE lane operations and the guest stack and calls. Calls are modelled as
 * the hardware does them: push the return address, then dispatch(c, target) runs the lifted body at target.
 */
#ifndef CPU64_H
#define CPU64_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#if defined(_MSC_VER)
#define CPU64_ALIGN16 __declspec(align(16))
#else
#define CPU64_ALIGN16 __attribute__((aligned(16)))
#endif

typedef CPU64_ALIGN16 union {
    float f32[4];
    double f64[2];
    int8_t i8[16];
    uint8_t u8[16];
    int16_t i16[8];
    uint16_t u16[8];
    int32_t i32[4];
    uint32_t u32[4];
    int64_t i64[2];
    uint64_t u64[2];
} XMM;

typedef struct CPU {
    uint64_t rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi;
    uint64_t r8, r9, r10, r11, r12, r13, r14, r15;
    uint64_t rip;
    uint8_t cf, pf, af, zf, sf, of, df;
    uint32_t mxcsr;
    /* xmm[16] is scratch: the VEX three-operand forms compute into it, so the destination can alias a source. */
    XMM xmm[17];
    /* The upper 128 bits of ymm0-15, kept in a parallel array so every existing 128-bit path keeps working
     * unchanged. The rules that make this correct are the ones the ISA states: a VEX.128 instruction ZEROES the
     * destination's upper half, a legacy SSE instruction leaves it alone, and a 256-bit operation reads and writes
     * both halves. Miss the first rule and a 256-bit read sees data from an earlier, unrelated 128-bit value. */
    XMM ymm_hi[17];
    /* x87. Win64 code contains almost none, but it does contain the CRT's inlined `fmod`, which is
     * `fld / fprem / fnstsw ax`; trapping it would abort the game. The registers are doubles, the same model the
     * 32-bit host uses (android-win32-d3d9-host/runtime/recomp_types.h). TOP lives in the status word exactly where
     * the hardware keeps it, so FNSTSW is a plain read and every push and pop updates the field a later FNSTSW sees. */
    double st[8];
    uint16_t fpu_sw;
    uint16_t fpu_cw;
    uint8_t fpu_tag[8];
} CPU;

/* Set by the host: the host address of guest address 0, and the TEB of the running thread (gs:). */
extern uint8_t *recomp_guest_base;
/* A host with several guest threads builds with -DRECOMP_TLS=_Thread_local, so gs: is per thread. */
#ifndef RECOMP_TLS
#define RECOMP_TLS
#endif
extern RECOMP_TLS uint8_t *recomp_gs_base;

/* The global dispatcher: runs the lifted body at a guest address. Provided by the generated dispatch table. */
void dispatch(CPU *c, uint64_t target);
/* The same, for an indirect jump (no return address was pushed). */
void dispatch_jmp(CPU *c, uint64_t target);
/* An instruction the lifter could not translate. Never returns. */
void recomp_todo(uint64_t address, const char *what);
#define RECOMP_TODO(address, what) recomp_todo((address), (what))

#define GVA(a) ((uint64_t)(a))

static inline uint8_t *recomp_host(uint64_t a) { return recomp_guest_base + a; }

static inline uint8_t rd8(uint64_t a) { uint8_t v; memcpy(&v, recomp_host(a), 1); return v; }
static inline uint16_t rd16(uint64_t a) { uint16_t v; memcpy(&v, recomp_host(a), 2); return v; }
static inline uint32_t rd32(uint64_t a) { uint32_t v; memcpy(&v, recomp_host(a), 4); return v; }
static inline uint64_t rd64(uint64_t a) { uint64_t v; memcpy(&v, recomp_host(a), 8); return v; }
static inline float rdf32(uint64_t a) { float v; memcpy(&v, recomp_host(a), 4); return v; }
static inline float rdss(uint64_t a) { float v; memcpy(&v, recomp_host(a), 4); return v; }
static inline double rdsd(uint64_t a) { double v; memcpy(&v, recomp_host(a), 8); return v; }
static inline XMM rdxm(uint64_t a) { XMM v; memcpy(&v, recomp_host(a), 16); return v; }
/* A 256-bit access is two 16-byte ones: the low half into the low register, the high half into ymm_hi. */
static inline void rdymm(uint64_t a, XMM *lo, XMM *hi)
{
    memcpy(lo, recomp_host(a), 16);
    memcpy(hi, recomp_host(a) + 16, 16);
}

static inline void wr8(uint64_t a, uint8_t v) { memcpy(recomp_host(a), &v, 1); }
static inline void wr16(uint64_t a, uint16_t v) { memcpy(recomp_host(a), &v, 2); }
static inline void wr32(uint64_t a, uint32_t v) { memcpy(recomp_host(a), &v, 4); }
static inline void wr64(uint64_t a, uint64_t v) { memcpy(recomp_host(a), &v, 8); }
static inline void wrxm(uint64_t a, XMM v) { memcpy(recomp_host(a), &v, 16); }
static inline void wrymm(uint64_t a, XMM lo, XMM hi)
{
    memcpy(recomp_host(a), &lo, 16);
    memcpy(recomp_host(a) + 16, &hi, 16);
}
static inline void wrss(uint64_t a, float v) { memcpy(recomp_host(a), &v, 4); }
static inline void wrsd(uint64_t a, double v) { memcpy(recomp_host(a), &v, 8); }

/* TEB-relative (gs:) accesses. */
static inline uint32_t rd_gs32(uint64_t off) { uint32_t v; memcpy(&v, recomp_gs_base + off, 4); return v; }
static inline uint64_t rd_gs64(uint64_t off) { uint64_t v; memcpy(&v, recomp_gs_base + off, 8); return v; }
static inline void wr_gs32(uint64_t off, uint32_t v) { memcpy(recomp_gs_base + off, &v, 4); }
static inline void wr_gs64(uint64_t off, uint64_t v) { memcpy(recomp_gs_base + off, &v, 8); }

/* Register views. A 32-bit write zero-extends; 8- and 16-bit writes keep the rest of the register. */
static inline uint8_t R8L(uint64_t x) { return (uint8_t)x; }
static inline uint8_t R8H(uint64_t x) { return (uint8_t)(x >> 8); }
static inline uint16_t R16(uint64_t x) { return (uint16_t)x; }
static inline uint32_t R32(uint64_t x) { return (uint32_t)x; }
#define SET64(dst, v) ((dst) = (uint64_t)(v))
#define SET32(dst, v) ((dst) = (uint64_t)(uint32_t)(v))
#define SET16(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFFFFu) | (uint16_t)(v))
#define SET8L(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFFu) | (uint8_t)(v))
#define SET8H(dst, v) ((dst) = ((dst) & ~(uint64_t)0xFF00u) | ((uint64_t)(uint8_t)(v) << 8))

/* The guest stack. */
static inline void push64(CPU *c, uint64_t v) { c->rsp -= 8; wr64(c->rsp, v); }
static inline uint64_t pop64(CPU *c) { uint64_t v = rd64(c->rsp); c->rsp += 8; return v; }

/* ---- x87 ----
 * Status word layout, the hardware one: IE DE ZE OE UE PE SF ES C0 C1 C2 TOP2 TOP1 TOP0 C3 B. TOP is part of it
 * because FNSTSW returns the whole word; keeping a second copy would be one more thing that can drift.
 *
 * A zeroed CPU is a valid x87 state: TOP = 0 and an empty stack with the default control word added by the host. The
 * only consumers in a Win64 binary are the compiler's inlined transcendental/remainder helpers, which empty and
 * reload the registers they use rather than relying on what was there.
 */
#define FPU_C0       0x0100u
#define FPU_C1       0x0200u
#define FPU_C2       0x0400u
#define FPU_C3       0x4000u
#define FPU_TOP_MASK 0x3800u
#define FPU_EXC_MASK 0x80FFu          /* IE..ES and B: the bits FNCLEX clears */

static inline int fpu_top(const CPU *c) { return (int)((c->fpu_sw & FPU_TOP_MASK) >> 11); }
static inline void fpu_set_top(CPU *c, int t)
{
    c->fpu_sw = (uint16_t)((c->fpu_sw & ~FPU_TOP_MASK) | ((unsigned)(t & 7) << 11));
}
static inline int fpu_phys(const CPU *c, int i) { return (fpu_top(c) + i) & 7; }
/* Reading an empty register does not return the stale value; the hardware stores the indefinite QNaN (this is what
 * an FST from an FFREE'd slot writes, and the differential harness checks it). */
static inline double fpu_indefinite(void)
{
    uint64_t ind = 0xFFF8000000000000ull;
    double v;
    memcpy(&v, &ind, sizeof v);
    return v;
}
static inline double fpu_st(const CPU *c, int i)
{
    int p = fpu_phys(c, i);
    return c->fpu_tag[p] ? c->st[p] : fpu_indefinite();
}
static inline void fpu_st_set(CPU *c, int i, double v)
{
    int p = fpu_phys(c, i);
    c->st[p] = v;
    c->fpu_tag[p] = 1;
}

static inline void fpu_push(CPU *c, double v)
{
    int t = (fpu_top(c) - 1) & 7;
    fpu_set_top(c, t);
    c->st[t] = v;
    c->fpu_tag[t] = 1;
}

static inline double fpu_pop(CPU *c)
{
    int t = fpu_top(c);
    double v = c->st[t];
    c->fpu_tag[t] = 0;
    fpu_set_top(c, (t + 1) & 7);
    return v;
}

/* FFREE marks a register empty without moving TOP. The value is left in place, as the hardware leaves it; the tag
 * only matters to a later FXAM/FNSTENV, which this runtime does not translate. */
static inline void fpu_free(CPU *c, int i) { c->fpu_tag[fpu_phys(c, i)] = 0; }

static inline void fpu_clear_exceptions(CPU *c) { c->fpu_sw &= (uint16_t)~FPU_EXC_MASK; }

static inline void fpu_init(CPU *c)
{
    memset(c->st, 0, sizeof c->st);
    memset(c->fpu_tag, 0, sizeof c->fpu_tag);
    c->fpu_sw = 0;
    c->fpu_cw = 0x027F;
}

/* FPREM/FPREM1.
 *
 * The hardware may need several passes and reports C2 = 1 (incomplete) between them; every caller loops until C2
 * clears, and the value the loop finally lands on is the exact IEEE remainder of the two doubles. Computing that
 * remainder directly and leaving C2 = 0 lands the same value on the first pass, so the caller's loop still
 * terminates and what it observes is identical. The low three quotient bits (C0 C3 C1 = Q2 Q1 Q0) come from the
 * exact remainder modulo 8|y|; that identity, and the invalid/empty cases below, are the ones the 32-bit runtime
 * checks against hardware (host/core.c void_fpu_remainder). */
static inline int fpu_is_snan(double v)
{
    uint64_t b;
    memcpy(&b, &v, sizeof b);
    return ((b >> 52) & 0x7FF) == 0x7FF && (b & 0x000FFFFFFFFFFFFFull) != 0 &&
           (b & 0x0008000000000000ull) == 0;
}

static inline void fpu_remainder(CPU *c, int nearest)
{
    double x = fpu_st(c, 0), y = fpu_st(c, 1);
    c->fpu_sw &= (uint16_t)~(FPU_C0 | FPU_C1 | FPU_C2 | FPU_C3);

    /* A NaN operand is propagated as itself (quieted if it was signaling), not replaced by the indefinite. That is
     * the IEEE rule and what the hardware does; only an invalid operation with no NaN input produces the indefinite
     * constant. With two NaNs the one carrying the larger significand wins (sign taken from it too), and a tie in
     * significand resolves to the positive one - measured, not guessed: it is the only way to reproduce all of
     * `fff8..02 / 7ff8..01` and `fff8..02 / 7ff8..02` against the real FPU. */
    if (isnan(x) || isnan(y)) {
        double n = x;
        if (isnan(x) && isnan(y)) {
            uint64_t bx, by;
            memcpy(&bx, &x, sizeof bx);
            memcpy(&by, &y, sizeof by);
            uint64_t sx = bx & 0x000FFFFFFFFFFFFFull, sy = by & 0x000FFFFFFFFFFFFFull;
            n = (sy > sx || (sy == sx && !(by >> 63))) ? y : x;
        } else if (isnan(y)) {
            n = y;
        }
        if (fpu_is_snan(n)) {
            uint64_t b;
            memcpy(&b, &n, sizeof b);
            b |= 0x0008000000000000ull;
            memcpy(&n, &b, sizeof n);
        }
        fpu_st_set(c, 0, n);
        return;
    }
    if (isinf(x) || y == 0.0) {
        /* Masked invalid operation stores the x87 "real indefinite" and leaves C2 clear, so the caller's loop ends. */
        fpu_st_set(c, 0, fpu_indefinite());
        return;
    }
    if (isinf(y) || x == 0.0) return;          /* remainder is x, quotient 0 */

    double rt = fmod(x, y);
    double r8 = fmod(x, 8.0 * y);
    if (isinf(8.0 * y)) r8 = x;                /* |y| near DBL_MAX: |q| < 8 already */
    unsigned q = (unsigned)nearbyint(fabs((r8 - rt) / y)) & 7u;
    double r = rt;
    if (nearest) {
        double rn = remainder(x, y);
        if (rn != rt) q = (q + 1u) & 7u;        /* quotient rounded away from zero */
        r = rn;
    }
    if (q & 1u) c->fpu_sw |= FPU_C1;
    if (q & 2u) c->fpu_sw |= FPU_C3;
    if (q & 4u) c->fpu_sw |= FPU_C0;
    fpu_st_set(c, 0, r);
}

/* RFLAGS as the PUSHF / POPF instructions see them. Bit 1 is always set. */
static inline uint64_t eflags_pack(const CPU *c)
{
    return 0x2u | (uint64_t)c->cf | ((uint64_t)c->pf << 2) | ((uint64_t)c->af << 4) | ((uint64_t)c->zf << 6)
         | ((uint64_t)c->sf << 7) | ((uint64_t)c->df << 10) | ((uint64_t)c->of << 11);
}
static inline void eflags_unpack(CPU *c, uint64_t v)
{
    c->cf = (v >> 0) & 1; c->pf = (v >> 2) & 1; c->af = (v >> 4) & 1; c->zf = (v >> 6) & 1;
    c->sf = (v >> 7) & 1; c->df = (v >> 10) & 1; c->of = (v >> 11) & 1;
}

/* Integer flags. Each takes operands of width sz (1, 2, 4 or 8 bytes), masks them to it, and returns the result
 * masked to it. */
static inline uint64_t size_mask(int sz) { return sz == 8 ? ~(uint64_t)0 : (((uint64_t)1 << (8 * sz)) - 1); }
static inline uint64_t sign_bit(int sz) { return (uint64_t)1 << (8 * sz - 1); }

static inline void flags_szp(CPU *c, uint64_t r, int sz)
{
    uint8_t low = (uint8_t)r, p = 1;
    for (int i = 0; i < 8; i++) p ^= (low >> i) & 1;
    c->pf = p;
    c->zf = r == 0;
    c->sf = (r & sign_bit(sz)) != 0;
}

static inline uint64_t flags_add(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x + y) & m;
    c->cf = r < x;
    c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_adc(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, ci = c->cf ? 1 : 0;
    uint64_t r = (x + y + ci) & m;
    c->cf = ci ? (r <= x) : (r < x);
    c->of = ((x ^ r) & (y ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_sub(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, r = (x - y) & m;
    c->cf = x < y;
    c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_sbb(CPU *c, uint64_t a, uint64_t b, int sz)
{
    uint64_t m = size_mask(sz), x = a & m, y = b & m, bi = c->cf ? 1 : 0;
    uint64_t r = (x - y - bi) & m;
    c->cf = bi ? (x <= y) : (x < y);
    c->of = ((x ^ y) & (x ^ r) & sign_bit(sz)) != 0;
    c->af = ((x ^ y ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

/* AND, OR, XOR, TEST: CF and OF clear, AF undefined (cleared here). */
static inline uint64_t flags_logicz(CPU *c, uint64_t v, int sz)
{
    uint64_t r = v & size_mask(sz);
    c->cf = 0; c->of = 0; c->af = 0;
    flags_szp(c, r, sz);
    return r;
}

/* INC and DEC leave CF alone. */
static inline uint64_t flags_incs(CPU *c, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v + 1) & m;
    c->of = v == (sign_bit(sz) - 1);
    c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t flags_decs(CPU *c, uint64_t x, int sz)
{
    uint64_t m = size_mask(sz), v = x & m, r = (v - 1) & m;
    c->of = v == sign_bit(sz);
    c->af = ((v ^ 1 ^ r) >> 4) & 1;
    flags_szp(c, r, sz);
    return r;
}

/* Shifts and rotates. The count is masked to 6 bits (5 below 64-bit); a zero count leaves the value and the flags. */
static inline unsigned count_mask(uint64_t cnt, int sz) { return (unsigned)(cnt & (sz == 8 ? 63u : 31u)); }

static inline uint64_t op_shl(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    int bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (x << n) & m;
    c->cf = n <= (unsigned)bits ? (x >> (bits - n)) & 1 : 0;
    if (n == 1) c->of = ((r & sign_bit(sz)) != 0) ^ c->cf;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_shr(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    if (!n) return x;
    uint64_t r = x >> n;
    c->cf = (x >> (n - 1)) & 1;
    if (n == 1) c->of = (x & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_sar(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    int sh = 64 - 8 * sz;
    if (!n) return x;
    int64_t s = (int64_t)(x << sh) >> sh;
    uint64_t r = (uint64_t)(s >> n) & m;
    c->cf = (uint64_t)(s >> (n - 1)) & 1;
    if (n == 1) c->of = 0;
    flags_szp(c, r, sz);
    return r;
}

/* RCL and RCR: rotate through CF. The count is masked as for the other shifts, then taken modulo width + 1. */
static inline uint64_t op_rcl(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n0 = count_mask(cnt, sz), bits = 8 * sz, n = n0 % (bits + 1);
    for (unsigned i = 0; i < n; i++) {
        uint64_t top = (x >> (bits - 1)) & 1;
        x = ((x << 1) | (c->cf ? 1u : 0u)) & m;
        c->cf = (uint8_t)top;
    }
    if (n0 == 1) c->of = ((x & sign_bit(sz)) != 0) ^ c->cf;
    return x;
}

static inline uint64_t op_rcr(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n0 = count_mask(cnt, sz), bits = 8 * sz, n = n0 % (bits + 1);
    for (unsigned i = 0; i < n; i++) {
        uint64_t low = x & 1;
        x = (x >> 1) | ((c->cf ? (uint64_t)1 : 0u) << (bits - 1));
        c->cf = (uint8_t)low;
    }
    if (n0 == 1) c->of = (((x >> (bits - 1)) ^ (x >> (bits - 2))) & 1) != 0;
    return x;
}

static inline uint64_t op_rol(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    unsigned bits = 8 * sz, k = n % bits;
    if (!n) return x;
    uint64_t r = k ? ((x << k) | (x >> (bits - k))) & m : x;
    c->cf = (uint8_t)(r & 1);
    if (n == 1) c->of = ((r & sign_bit(sz)) != 0) ^ c->cf;
    return r;
}

static inline uint64_t op_ror(CPU *c, uint64_t v, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = v & m;
    unsigned n = count_mask(cnt, sz);
    unsigned bits = 8 * sz, k = n % bits;
    if (!n) return x;
    uint64_t r = k ? ((x >> k) | (x << (bits - k))) & m : x;
    c->cf = (uint8_t)((r >> (bits - 1)) & 1);
    if (n == 1) c->of = (((r >> (bits - 1)) ^ (r >> (bits - 2))) & 1) != 0;
    return r;
}

static inline uint64_t op_shld(CPU *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = d & m, y = s & m;
    unsigned n = count_mask(cnt, sz), bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (((x << n) | (y >> (bits - n))) & m);
    c->cf = (x >> (bits - n)) & 1;
    if (n == 1) c->of = ((r ^ x) & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

static inline uint64_t op_shrd(CPU *c, uint64_t d, uint64_t s, uint64_t cnt, int sz)
{
    uint64_t m = size_mask(sz), x = d & m, y = s & m;
    unsigned n = count_mask(cnt, sz), bits = 8 * sz;
    if (!n) return x;
    uint64_t r = (((x >> n) | (y << (bits - n))) & m);
    c->cf = (x >> (n - 1)) & 1;
    if (n == 1) c->of = ((r ^ x) & sign_bit(sz)) != 0;
    flags_szp(c, r, sz);
    return r;
}

/* BT, BTS, BTR, BTC: the bit index is taken modulo the operand width. */
static inline void op_bt(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    c->cf = (v >> (idx & (8 * sz - 1))) & 1;
}
static inline uint64_t op_bts(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v | b) & size_mask(sz);
}
static inline uint64_t op_btr(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v & ~b) & size_mask(sz);
}
static inline uint64_t op_btc(CPU *c, uint64_t v, uint64_t idx, int sz)
{
    uint64_t b = (uint64_t)1 << (idx & (8 * sz - 1));
    c->cf = (v & b) != 0;
    return (v ^ b) & size_mask(sz);
}

/* BSF and BSR: the index of the lowest or highest set bit; the caller handles a zero source. */
static inline uint64_t op_bsf(CPU *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 0;
    (void)dst;
    while (!((x >> i) & 1)) i++;
    c->zf = 0;
    return i;
}
static inline uint64_t op_bsr(CPU *c, uint64_t dst, uint64_t s, int sz)
{
    uint64_t x = s & size_mask(sz);
    unsigned i = 8 * sz - 1;
    (void)dst;
    while (!((x >> i) & 1)) i--;
    c->zf = 0;
    return i;
}

/* Flags the hardware leaves undefined after a zero-source BSF or BSR. */
static inline void bitscan_undef_flags(CPU *c)
{
    c->cf = 0; c->of = 0; c->sf = 0; c->af = 0; c->pf = 0;
}

/* Interlocked operations on a guest address: the LOCK prefix of XADD and CMPXCHG. */
#if defined(_MSC_VER)
#include <intrin.h>
static inline uint32_t atomic_xadd32(uint64_t a, uint32_t v)
{
    return (uint32_t)_InterlockedExchangeAdd((volatile long *)recomp_host(a), (long)v);
}
static inline uint64_t atomic_xadd64(uint64_t a, uint64_t v)
{
    return (uint64_t)_InterlockedExchangeAdd64((volatile __int64 *)recomp_host(a), (__int64)v);
}
static inline uint32_t atomic_cmpxchg32(uint64_t a, uint32_t expected, uint32_t desired)
{
    return (uint32_t)_InterlockedCompareExchange((volatile long *)recomp_host(a), (long)desired, (long)expected);
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    return (uint64_t)_InterlockedCompareExchange64((volatile __int64 *)recomp_host(a), (__int64)desired,
                                                   (__int64)expected);
}
#else
static inline uint32_t atomic_xadd32(uint64_t a, uint32_t v)
{
    return __atomic_fetch_add((uint32_t *)recomp_host(a), v, __ATOMIC_SEQ_CST);
}
static inline uint64_t atomic_xadd64(uint64_t a, uint64_t v)
{
    return __atomic_fetch_add((uint64_t *)recomp_host(a), v, __ATOMIC_SEQ_CST);
}
static inline uint32_t atomic_cmpxchg32(uint64_t a, uint32_t expected, uint32_t desired)
{
    uint32_t old = expected;
    __atomic_compare_exchange_n((uint32_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return old;
}
static inline uint64_t atomic_cmpxchg64(uint64_t a, uint64_t expected, uint64_t desired)
{
    uint64_t old = expected;
    __atomic_compare_exchange_n((uint64_t *)recomp_host(a), &old, desired, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return old;
}
#endif

/* BSWAP. */
static inline uint16_t bswap16(uint64_t x) { return (uint16_t)(((x & 0xFF) << 8) | ((x >> 8) & 0xFF)); }
#if defined(_MSC_VER)
static inline uint32_t bswap32(uint64_t x) { return _byteswap_ulong((unsigned long)x); }
static inline uint64_t bswap64(uint64_t x) { return _byteswap_uint64(x); }
#else
static inline uint32_t bswap32(uint64_t x) { return __builtin_bswap32((uint32_t)x); }
static inline uint64_t bswap64(uint64_t x) { return __builtin_bswap64(x); }
#endif

/* LFENCE, SFENCE, MFENCE: a full barrier, since the lifted code runs on a weaker memory model than x86's. */
#if defined(_MSC_VER)
static inline void recomp_fence(void) { _ReadWriteBarrier(); __faststorefence(); }
#else
static inline void recomp_fence(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#endif

/* MUL and IMUL with a 64-bit operand: the low half is returned, the high half is written through hi. */
#if defined(_MSC_VER)
static inline uint64_t mulu64_128(uint64_t a, uint64_t b, uint64_t *hi) { return _umul128(a, b, hi); }
static inline uint64_t muls64_128(int64_t a, int64_t b, uint64_t *hi) { return (uint64_t)_mul128(a, b, (__int64 *)hi); }
#else
static inline uint64_t mulu64_128(uint64_t a, uint64_t b, uint64_t *hi)
{
    unsigned __int128 p = (unsigned __int128)a * b;
    *hi = (uint64_t)(p >> 64);
    return (uint64_t)p;
}
static inline uint64_t muls64_128(int64_t a, int64_t b, uint64_t *hi)
{
    __int128 p = (__int128)a * b;
    *hi = (uint64_t)((unsigned __int128)p >> 64);
    return (uint64_t)p;
}
#endif

/* DIV and IDIV with a 64-bit divisor: the numerator is the full RDX:RAX pair, 128 bits. These return the quotient
 * and remainder through q and r, and 0 when the hardware would have raised #DE - a zero divisor, or a quotient that
 * does not fit in 64 bits. The lifted code reports that case instead of inventing an answer.
 *
 * The shape a compiler actually emits - `xor edx,edx` or `cqo` first, so the numerator is already zero- or
 * sign-extended - takes the first branch and costs one native division. The shift-subtract loop is only for a
 * genuine 128-bit numerator, which is why it is not optimised for speed. */
static inline int divu128_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t *q, uint64_t *r)
{
    if (d == 0 || hi >= d) return 0;
    if (hi == 0) { *q = lo / d; *r = lo % d; return 1; }
    {
        uint64_t rem = hi, quo = 0;
        for (int i = 63; i >= 0; i--) {
            /* rem is always below d, but a set top bit means the doubled value is above 2^64 and is larger than d,
             * so that step always subtracts. */
            uint64_t carry = rem >> 63;
            rem = (rem << 1) | ((lo >> i) & 1);
            quo <<= 1;
            if (carry || rem >= d) { rem -= d; quo |= 1; }
        }
        *q = quo; *r = rem;
        return 1;
    }
}

static inline int divs128_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t *q, uint64_t *r)
{
    int neg_n, neg_d, neg_q;
    uint64_t nh, nl, dd, uq, ur;
    if (d == 0) return 0;
    if (hi == (uint64_t)((int64_t)lo >> 63)) {
        int64_t n = (int64_t)lo, dv = (int64_t)d;
        if (dv == -1 && n == INT64_MIN) return 0;      /* -2^63 / -1 overflows */
        *q = (uint64_t)(n / dv);
        *r = (uint64_t)(n % dv);
        return 1;
    }
    neg_n = (int64_t)hi < 0;
    neg_d = (int64_t)d < 0;
    nh = hi; nl = lo; dd = d;
    if (neg_n) { nl = ~nl + 1; nh = ~nh + (nl == 0); }  /* 128-bit two's-complement negate */
    if (neg_d) dd = ~d + 1;
    if (!divu128_64(nh, nl, dd, &uq, &ur)) return 0;
    neg_q = neg_n ^ neg_d;
    if (neg_q ? uq > ((uint64_t)1 << 63) : uq > (uint64_t)INT64_MAX) return 0;
    *q = neg_q ? ~uq + 1 : uq;
    *r = neg_n ? ~ur + 1 : ur;                          /* the remainder takes the dividend's sign */
    return 1;
}

/* SSE scalar and packed lane operations. The lane type picks the overload where C has no overloading. */
static inline float sse_minf(float a, float b) { return a < b ? a : b; }
static inline float sse_maxf(float a, float b) { return a > b ? a : b; }
static inline double sse_mind(double a, double b) { return a < b ? a : b; }
static inline double sse_maxd(double a, double b) { return a > b ? a : b; }
static inline float sse_rcp(float a) { return 1.0f / a; }
static inline float sse_rsqrt(float a) { return 1.0f / sqrtf(a); }

/* Conversions with truncation. Out of range and NaN give x86's "integer indefinite" (the most negative value). */
static inline int32_t sse_cvtt_i32_d(double v)
{
    if (!(v > -2147483649.0 && v < 2147483648.0)) return INT32_MIN;
    return (int32_t)v;
}
static inline int64_t sse_cvtt_i64_d(double v)
{
    if (!(v >= -9223372036854775808.0 && v < 9223372036854775808.0)) return INT64_MIN;
    return (int64_t)v;
}
static inline int32_t sse_cvtt_i32_f(float v) { return sse_cvtt_i32_d((double)v); }
static inline int64_t sse_cvtt_i64_f(float v) { return sse_cvtt_i64_d((double)v); }
#define sse_cvtt_i32(v) _Generic((v), float: sse_cvtt_i32_f, double: sse_cvtt_i32_d)(v)
#define sse_cvtt_i64(v) _Generic((v), float: sse_cvtt_i64_f, double: sse_cvtt_i64_d)(v)

/* MOVSS / MOVSD loaded from memory: the low lane is set and the rest of the register is cleared. */
static inline void sse_load_ss(XMM *d, float v) { d->u64[0] = 0; d->u64[1] = 0; d->f32[0] = v; }
static inline void sse_load_sd(XMM *d, double v) { d->u64[0] = 0; d->u64[1] = 0; d->f64[0] = v; }

/* MOVMSKPS / MOVMSKPD: the sign bit of each lane, one bit per lane. */
static inline int sse_movmskps(const XMM *x)
{
    int m = 0;
    for (int i = 0; i < 4; i++) m |= (int)((x->u32[i] >> 31) & 1) << i;
    return m;
}
static inline int sse_movmskpd(const XMM *x)
{
    return (int)((x->u64[0] >> 63) & 1) | (int)((x->u64[1] >> 63) & 1) << 1;
}

/* VPMOVMSKB with a 256-bit source: 32 sign bits, the low half's first. */
static inline uint32_t sse_movmskb_32(const XMM *lo, const XMM *hi)
{
    uint32_t m = 0;
    for (int i = 0; i < 16; i++) {
        m |= (uint32_t)((lo->u8[i] >> 7) & 1) << i;
        m |= (uint32_t)((hi->u8[i] >> 7) & 1) << (16 + i);
    }
    return m;
}

/* PCMPISTRI: compare two implicit-length strings of 8-bit elements and return the index the instruction writes to
 * ECX. The two operands have distinct roles, and getting them the wrong way round is invisible with random data
 * because a match is rare either way - the point of this comment is that the roles were measured against the
 * hardware, not guessed:
 *
 *   - equal any and ranges ask "which elements of the SECOND string occur in (or fall inside a range of)
 *     elements of the first", so the result has one bit per element of the second string.
 *   - equal each walks the register position by position. A position where both strings have ended counts as equal
 *     (two terminators match); a position past only one of them does not; inside the overlap the bytes must be
 *     equal. So an empty string against a non-empty one sets every bit from the longer length upwards.
 *   - equal ordered searches the FIRST string (the needle, whose null bounds it) inside the SECOND string (the
 *     haystack). A match at offset j needs the needle's elements to equal haystack[j..], limited to the bytes that
 *     still fit in the register (16 - j). An empty needle therefore reports a match at every offset.
 *
 * imm8[5:4] then turns that result into IntRes2 - positive, negative, or the same masked to the valid elements.
 * The valid elements are those of the second string for every mode except equal each, which is always fully valid.
 * Masked negative is normally the complement of the positive result intersected with those valid elements. Equal
 * each is the exception: its masked negative is NOT that complement. It keeps the both-ended positions (which the
 * positive result counts as matches) while dropping the equal bytes and the positions where only one string has
 * ended, which is what the hardware does; it was derived from a probe that calls _mm_cmpistri/_mm_cmpistrm over
 * every imm8 and every (length1, length2) pair, and that probe is the regression gate for this function. imm8[6]
 * picks the first or the last set bit as the index.
 *
 * The flags are the instruction's own, not the arithmetic ones: CF is "IntRes2 is non-zero", ZF says the second
 * string contained a null, SF says the first did, OF is IntRes2[0], and AF and PF are cleared.
 *
 * Only the 8-bit element size is implemented: imm8[1:0] = 01 selects the word form, which shares this structure
 * but appears nowhere in these images (every site is the CRT's byte-oriented strchr/strrchr/strspn/strstr), so the
 * lifter turns it into a TODO rather than translating it half-way. */
static inline uint32_t sse_pcmpistri(CPU *c, XMM a, XMM b, unsigned imm)
{
    unsigned res1 = 0, res2, valid, each_past = 0;
    int len1 = 16, len2 = 16, i, j, each = 0, ordered = 0;

    for (i = 0; i < 16; i++) if (a.u8[i] == 0) { len1 = i; break; }
    for (j = 0; j < 16; j++) if (b.u8[j] == 0) { len2 = j; break; }

    switch ((imm >> 2) & 3) {
    case 0:   /* equal any: one result bit per element of the second string */
        valid = (1u << len2) - 1;
        for (j = 0; j < len2; j++)
            for (i = 0; i < len1; i++)
                if (b.u8[j] == a.u8[i]) { res1 |= 1u << j; break; }
        break;
    case 1:   /* ranges: pairs of the first string bound each element of the second */
        valid = (1u << len2) - 1;
        for (j = 0; j < len2; j++)
            for (i = 0; i + 1 < len1; i += 2)
                if (a.u8[i] <= b.u8[j] && b.u8[j] <= a.u8[i + 1]) { res1 |= 1u << j; break; }
        break;
    case 2:   /* equal each: overlap compares bytes, shared "past the end" positions match, mixed ones do not */
    {
        int n = len1 < len2 ? len1 : len2;
        int m = len1 > len2 ? len1 : len2;
        valid = 0xFFFFu;
        each = 1;
        /* The positions from the longer string's end onwards are past BOTH strings, and two terminators count as a
         * match. Masked negative is the one polarity that does not follow from the others: it drops the equal
         * bytes and the positions where only one string has ended, and keeps these both-ended positions. */
        each_past = ~((1u << m) - 1) & 0xFFFFu;
        for (i = 0; i < n; i++)
            if (a.u8[i] == b.u8[i]) res1 |= 1u << i;
        res1 |= each_past;
        break;
    }
    default:  /* equal ordered: the first string searched inside the second */
        ordered = 1;
        valid = (1u << len2) - 1;
        for (j = 0; j < 16; j++) {
            /* The needle elements that this offset can still show are the ones inside the register window, and
             * they must also lie inside the haystack's valid bytes - a match that runs past the haystack's null
             * is not a match. An empty needle matches everywhere. */
            int n = 16 - j;
            if (n > len1) n = len1;
            if (n > 0) {
                if (j + n > len2) continue;
                for (i = 0; i < n; i++) if (b.u8[i + j] != a.u8[i]) break;
                if (i < n) continue;
            }
            res1 |= 1u << j;
        }
        break;
    }

    switch ((imm >> 4) & 3) {
    case 0:  res2 = res1; break;
    case 1:  res2 = ~res1 & 0xFFFFu; break;
    case 2:
        /* An empty needle in equal ordered matches every offset, including those past the haystack's null, so the
         * masked positive is the full result rather than the result limited to the haystack's valid elements. */
        res2 = (ordered && len1 == 0) ? res1 : (res1 & valid);
        break;
    default:
        /* Plain masked negative works for every mode but two special shapes. Equal each keeps its both-ended lanes
         * even though the positive result counts them as matches (so negating it would clear them). Equal ordered
         * with an empty needle has a full positive result, so its masked negative is the complement of the valid
         * elements, not of the result. */
        if (each)              res2 = (((~res1) & ((1u << len2) - 1)) | each_past);
        else if (ordered && len1 == 0) res2 = (~valid) & 0xFFFFu;
        else                   res2 = ~res1 & valid;
        break;
    }

    c->cf = res2 != 0;
    c->zf = len2 != 16;
    c->sf = len1 != 16;
    c->of = res2 & 1u;
    c->af = 0;
    c->pf = 0;
    if (!res2) return 16;
    if (imm & 0x40) { for (i = 15; i >= 0; i--) if (res2 >> i & 1) return (uint32_t)i; }
    else            { for (i = 0; i < 16; i++)   if (res2 >> i & 1) return (uint32_t)i; }
    return 16;
}

/* UCOMISS / COMISS / UCOMISD / COMISD: ZF, PF, CF as the hardware sets them; OF, SF, AF cleared. */
static inline void sse_compare_impl(CPU *c, int unordered, int equal, int less)
{
    c->of = 0; c->sf = 0; c->af = 0;
    if (unordered) { c->zf = 1; c->pf = 1; c->cf = 1; return; }
    c->pf = 0;
    c->zf = equal;
    c->cf = less;
}
static inline void sse_compare_fs(CPU *c, float a, float b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
static inline void sse_compare_ds(CPU *c, double a, double b)
{
    sse_compare_impl(c, a != a || b != b, a == b, a < b);
}
#define sse_compare(c, a, b) _Generic((a), float: sse_compare_fs, double: sse_compare_ds)((c), (a), (b))

/* CPUID and XGETBV answer for the same feature set: x87 and SSE state enabled, no AVX state. */
#define RECOMP_XCR0 0x3ull

/* C++ EH frame tracking for a function with handlers. The 64-bit EH runtime is not modelled yet: the host has to
 * provide these, so a function with handlers cannot be linked until it does. */
void recomp_eh_enter(uint64_t func);
void recomp_eh_leave(void);
#define ES3_EH_ENTER(f) recomp_eh_enter(f)
#define ES3_EH_LEAVE() recomp_eh_leave()

/* CPUID with a fixed answer: the leaves the game reads, not the host CPU. Leaf 1 reports SSE, SSE2 and SSE3. */
void do_cpuid(CPU *c);

#endif
