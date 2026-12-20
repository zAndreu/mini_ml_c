#include "rng.h"

#include <stdatomic.h>
#include <time.h>

static inline uint64_t rotl(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

static inline uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

void rng_seed(rng_t *rng, uint64_t seed) {
  if (rng == NULL) {
    return;
  }
  uint64_t sm = seed;
  rng->s[0] = splitmix64(&sm);
  rng->s[1] = splitmix64(&sm);
  rng->s[2] = splitmix64(&sm);
  rng->s[3] = splitmix64(&sm);

  if ((rng->s[0] | rng->s[1] | rng->s[2] | rng->s[3]) == 0ULL) {
    rng->s[0] = 0x9e3779b97f4a7c15ULL;
  }
}

uint64_t rng_auto_seed(void) {
  static _Atomic uint64_t counter = 0ULL;
  const uint64_t id =
      atomic_fetch_add_explicit(&counter, 1ULL, memory_order_relaxed);
  const uint64_t t = (uint64_t)time(NULL);
  const uint64_t addr = (uint64_t)(uintptr_t)&counter;
  uint64_t sm = t ^ (id * 0x9e3779b97f4a7c15ULL) ^ addr;
  return splitmix64(&sm);
}

rng_t rng_derive(uint64_t base_seed, uint64_t stream_id) {
  rng_t child;
  uint64_t sm = base_seed ^ ((stream_id + 1ULL) * 0x9e3779b97f4a7c15ULL);
  rng_seed(&child, splitmix64(&sm));
  return child;
}

uint64_t rng_next_u64(rng_t *rng) {
  if (rng == NULL) {
    return 0ULL;
  }
  const uint64_t result = rotl(rng->s[1] * 5ULL, 7) * 9ULL;
  const uint64_t t = rng->s[1] << 17;

  rng->s[2] ^= rng->s[0];
  rng->s[3] ^= rng->s[1];
  rng->s[1] ^= rng->s[2];
  rng->s[0] ^= rng->s[3];

  rng->s[2] ^= t;
  rng->s[3] = rotl(rng->s[3], 45);

  return result;
}

uint64_t rng_next_bounded(rng_t *rng, uint64_t bound) {
  if (rng == NULL || bound <= 1ULL) {
    return 0ULL;
  }
  const uint64_t threshold = (0ULL - bound) % bound;
  for (;;) {
    const uint64_t r = rng_next_u64(rng);
    if (r >= threshold) {
      return r % bound;
    }
  }
}

double rng_uniform(rng_t *rng) {
  if (rng == NULL) {
    return 0.0;
  }
  return (double)(rng_next_u64(rng) >> 11) * 0x1.0p-53;
}

double rng_uniform_range(rng_t *rng, double min, double max) {
  return min + rng_uniform(rng) * (max - min);
}

void rng_shuffle_size(rng_t *rng, size_t *indices, size_t count) {
  if (rng == NULL || indices == NULL || count < 2u) {
    return;
  }
  for (size_t i = count - 1u; i > 0u; --i) {
    const size_t j = (size_t)rng_next_bounded(rng, (uint64_t)(i + 1u));
    const size_t tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }
}
