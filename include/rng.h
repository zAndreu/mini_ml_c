#ifndef RNG_H
#define RNG_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  uint64_t s[4];
} rng_t;

void rng_seed(rng_t *rng, uint64_t seed);

uint64_t rng_auto_seed(void);

rng_t rng_derive(uint64_t base_seed, uint64_t stream_id);

uint64_t rng_next_u64(rng_t *rng);
uint64_t rng_next_bounded(rng_t *rng, uint64_t bound);

double rng_uniform(rng_t *rng);
double rng_uniform_range(rng_t *rng, double min, double max);

void rng_shuffle_size(rng_t *rng, size_t *indices, size_t count);

#endif /* RNG_H */
