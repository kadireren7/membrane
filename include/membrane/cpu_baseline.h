#ifndef MEMBRANE_CPU_BASELINE_H
# define MEMBRANE_CPU_BASELINE_H

/*
 * v1.3 (Milestone N4): packaged x86-64 builds (MEMBRANE_PORTABLE_CPU)
 * pin ggml's CPU code to AVX2/FMA/F16C. On a CPU without those, the
 * first ggml kernel would die with an illegal-instruction fault and no
 * explanation. membrane_cpu_missing_feature() is called first thing in
 * main() and lets the binary print a clear message instead.
 *
 * Best effort, stated honestly: this file itself is compiled without
 * AVX flags and runs before any ggml kernel, but a platform loader that
 * runs AVX2 code while loading a shared ggml library before main()
 * would still fault first. Non-x86 and non-portable builds always pass.
 */

# if defined(MEMBRANE_REQUIRE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#  if defined(_MSC_VER) && !defined(__clang__)
#   include <intrin.h>
#   include <immintrin.h>
#  else
#   include <cpuid.h>
#  endif

static inline void	membrane_cpuid(unsigned int leaf, unsigned int sub,
						unsigned int r[4])
{
#  if defined(_MSC_VER) && !defined(__clang__)
	int	regs[4];

	__cpuidex(regs, (int)leaf, (int)sub);
	r[0] = (unsigned int)regs[0];
	r[1] = (unsigned int)regs[1];
	r[2] = (unsigned int)regs[2];
	r[3] = (unsigned int)regs[3];
#  else
	__cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#  endif
}

static inline unsigned long long	membrane_xgetbv0(void)
{
#  if defined(_MSC_VER) && !defined(__clang__)
	return (_xgetbv(0));
#  else
	unsigned int	lo;
	unsigned int	hi;

	__asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	return (((unsigned long long)hi << 32) | lo);
#  endif
}

/* NULL if the CPU (and OS) can run this build; otherwise the name of
 * the first missing feature. */
static inline const char	*membrane_cpu_missing_feature(void)
{
	unsigned int	r[4];
	unsigned int	max_leaf;

	membrane_cpuid(0, 0, r);
	max_leaf = r[0];
	if (max_leaf < 7)
		return ("AVX2");
	membrane_cpuid(1, 0, r);
	if (!(r[2] & (1u << 27)) || !(r[2] & (1u << 28)))
		return ("AVX");
	if ((membrane_xgetbv0() & 0x6) != 0x6)
		return ("AVX (operating-system support)");
	if (!(r[2] & (1u << 12)))
		return ("FMA");
	if (!(r[2] & (1u << 29)))
		return ("F16C");
	membrane_cpuid(7, 0, r);
	if (!(r[1] & (1u << 5)))
		return ("AVX2");
	return ((const char *)0);
}
# else
static inline const char	*membrane_cpu_missing_feature(void)
{
	return ((const char *)0);
}
# endif

#endif
