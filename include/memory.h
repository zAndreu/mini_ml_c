#ifndef MEMORY_H
#define MEMORY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ML_DEFAULT_ALIGNMENT 64u

/* Reserva y liberación alineadas portables (alignment potencia de 2) */
void *aligned_malloc_portable(size_t size, size_t alignment);
void *aligned_calloc_portable(size_t count, size_t elem_size, size_t alignment);
void aligned_free_portable(void *ptr);

/* Arena allocator (bump allocator por bloques encadenados) */
typedef struct arena_block {
  struct arena_block *next;
  size_t capacity;
  size_t used;
  uint8_t *data;
} arena_block_t;

typedef struct {
  arena_block_t *head;
  arena_block_t *current;
  size_t default_block_size;
  size_t total_allocated;
  size_t current_used;
  size_t peak_used; /* Pico histórico de ocupación */
} arena_t;

bool arena_init(arena_t *arena, size_t default_block_size);
void arena_destroy(arena_t *arena);

void *arena_alloc(arena_t *arena, size_t size, size_t alignment);
void *arena_calloc(arena_t *arena, size_t count, size_t elem_size,
                   size_t alignment);

void arena_reset(arena_t *arena);

size_t arena_used(const arena_t *arena);

#endif /* MEMORY_H */
