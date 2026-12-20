#if !defined(_WIN32) &&                                                        \
    (defined(__unix__) || defined(__APPLE__) || defined(__linux__))
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L
#endif
#endif

#include "memory.h"

#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__unix__) || defined(__APPLE__) || defined(__linux__)
#include <unistd.h>
#endif

static bool is_power_of_two(size_t x) {
  return (x != 0u) && ((x & (x - 1u)) == 0u);
}

static bool align_up_uintptr(uintptr_t addr, size_t alignment, uintptr_t *out) {
  const uintptr_t mask = (uintptr_t)(alignment - 1u);
  if (addr > UINTPTR_MAX - mask) {
    return false;
  }
  *out = (addr + mask) & ~mask;
  return true;
}

void *aligned_malloc_portable(size_t size, size_t alignment) {
  if (size == 0u || !is_power_of_two(alignment)) {
    return NULL;
  }

  size_t alloc_align = alignment;
#if !defined(_WIN32)
  /* posix_memalign exige múltiplo de sizeof(void *) */
  if (alloc_align < sizeof(void *)) {
    alloc_align = sizeof(void *);
  }
#endif

  if (size > SIZE_MAX - (alloc_align - 1u)) {
    return NULL;
  }
  const size_t aligned_size = (size + (alloc_align - 1u)) & ~(alloc_align - 1u);

#if defined(_WIN32)
  return _aligned_malloc(aligned_size, alloc_align);
#elif (defined(__unix__) || defined(__APPLE__) || defined(__linux__)) &&       \
    defined(_POSIX_VERSION) && (_POSIX_VERSION >= 200112L)
  void *ptr = NULL;
  if (posix_memalign(&ptr, alloc_align, aligned_size) != 0) {
    return NULL;
  }
  return ptr;
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  return aligned_alloc(alloc_align, aligned_size);
#else
  (void)aligned_size;
  return NULL;
#endif
}

void *aligned_calloc_portable(size_t count, size_t elem_size,
                              size_t alignment) {
  if (count == 0u || elem_size == 0u) {
    return NULL;
  }
  if (count > SIZE_MAX / elem_size) {
    return NULL;
  }
  const size_t total = count * elem_size;
  void *ptr = aligned_malloc_portable(total, alignment);
  if (ptr == NULL) {
    return NULL;
  }
  memset(ptr, 0, total);
  return ptr;
}

void aligned_free_portable(void *ptr) {
  if (ptr == NULL) {
    return;
  }
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  free(ptr);
#endif
}

static arena_block_t *arena_create_block(size_t capacity, size_t alignment) {
  arena_block_t *block = (arena_block_t *)malloc(sizeof(*block));
  if (block == NULL) {
    return NULL;
  }

  const size_t block_align =
      (alignment > ML_DEFAULT_ALIGNMENT) ? alignment : ML_DEFAULT_ALIGNMENT;
  block->data = (uint8_t *)aligned_malloc_portable(capacity, block_align);
  if (block->data == NULL) {
    free(block);
    return NULL;
  }

  block->next = NULL;
  block->capacity = capacity;
  block->used = 0u;
  return block;
}

static void *block_try_alloc(arena_block_t *b, size_t size, size_t alignment,
                             size_t *out_delta) {
  const uintptr_t base = (uintptr_t)b->data;
  const uintptr_t cur = base + b->used;
  uintptr_t aligned = 0u;

  if (!align_up_uintptr(cur, alignment, &aligned)) {
    return NULL;
  }

  const size_t padding = (size_t)(aligned - cur);
  if (padding > b->capacity - b->used) {
    return NULL;
  }
  if (size > b->capacity - b->used - padding) {
    return NULL;
  }

  const size_t delta = padding + size;
  b->used += delta;
  *out_delta = delta;
  return (void *)aligned;
}

bool arena_init(arena_t *arena, size_t default_block_size) {
  if (arena == NULL || default_block_size == 0u) {
    return false;
  }

  memset(arena, 0, sizeof(*arena));
  arena_block_t *first =
      arena_create_block(default_block_size, ML_DEFAULT_ALIGNMENT);
  if (first == NULL) {
    return false;
  }

  arena->head = first;
  arena->current = first;
  arena->default_block_size = default_block_size;
  arena->total_allocated = default_block_size;
  return true;
}

void arena_destroy(arena_t *arena) {
  if (arena == NULL) {
    return;
  }

  arena_block_t *b = arena->head;
  while (b != NULL) {
    arena_block_t *next = b->next;
    aligned_free_portable(b->data);
    free(b);
    b = next;
  }

  memset(arena, 0, sizeof(*arena));
}

void *arena_alloc(arena_t *arena, size_t size, size_t alignment) {
  if (arena == NULL || arena->head == NULL || size == 0u ||
      !is_power_of_two(alignment)) {
    return NULL;
  }

  if (arena->current == NULL) {
    arena->current = arena->head;
  }

  arena_block_t *b = arena->current;
  arena_block_t *last = b;

  while (b != NULL) {
    size_t delta = 0u;
    void *ptr = block_try_alloc(b, size, alignment, &delta);
    if (ptr != NULL) {
      arena->current = b;
      arena->current_used += delta;
      if (arena->current_used > arena->peak_used) {
        arena->peak_used = arena->current_used;
      }
      return ptr;
    }
    last = b;
    b = b->next;
  }

  const size_t new_cap =
      (arena->default_block_size > size) ? arena->default_block_size : size;
  arena_block_t *new_block = arena_create_block(new_cap, alignment);
  if (new_block == NULL) {
    return NULL;
  }

  last->next = new_block;
  arena->total_allocated += new_cap;
  arena->current = new_block;

  size_t delta = 0u;
  void *ptr = block_try_alloc(new_block, size, alignment, &delta);
  if (ptr == NULL) {
    return NULL;
  }
  arena->current_used += delta;
  if (arena->current_used > arena->peak_used) {
    arena->peak_used = arena->current_used;
  }
  return ptr;
}

void *arena_calloc(arena_t *arena, size_t count, size_t elem_size,
                   size_t alignment) {
  if (count == 0u || elem_size == 0u) {
    return NULL;
  }
  if (count > SIZE_MAX / elem_size) {
    return NULL;
  }
  const size_t total = count * elem_size;
  void *ptr = arena_alloc(arena, total, alignment);
  if (ptr == NULL) {
    return NULL;
  }
  memset(ptr, 0, total);
  return ptr;
}

void arena_reset(arena_t *arena) {
  if (arena == NULL) {
    return;
  }

  for (arena_block_t *b = arena->head; b != NULL; b = b->next) {
    b->used = 0u;
  }
  arena->current = arena->head;
  arena->current_used = 0u;
}

size_t arena_used(const arena_t *arena) {
  if (arena == NULL) {
    return 0u;
  }
  return arena->current_used;
}
