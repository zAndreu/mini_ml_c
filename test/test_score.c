#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matrix.h"
#include "memory.h"
#include "mini_ml.h"
#include "rng.h"

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

static void test_rng(void) {
  rng_t a, b;
  rng_seed(&a, 12345ULL);
  rng_seed(&b, 12345ULL);

  for (size_t i = 0; i < 64u; ++i) {
    CHECK(rng_next_u64(&a) == rng_next_u64(&b),
          "misma semilla debe producir secuencia idéntica");
  }

  rng_t s1 = rng_derive(42ULL, 0ULL);
  rng_t s2 = rng_derive(42ULL, 1ULL);
  rng_t s1_repeat = rng_derive(42ULL, 0ULL);
  CHECK(rng_next_u64(&s1) == rng_next_u64(&s1_repeat),
        "rng_derive debe ser determinista");
  CHECK(rng_next_u64(&s1) != rng_next_u64(&s2),
        "streams distintos deben divergir");

  for (size_t i = 0; i < 1000u; ++i) {
    double u = rng_uniform(&a);
    CHECK(u >= 0.0 && u < 1.0, "rng_uniform fuera de [0, 1)");
    double r = rng_uniform_range(&a, -2.5, 3.5);
    CHECK(r >= -2.5 && r < 3.5, "rng_uniform_range fuera de rango");
  }

  enum { N = 64 };
  size_t idx1[N], idx2[N];
  bool seen[N];
  for (size_t i = 0; i < N; ++i) {
    idx1[i] = i;
    idx2[i] = i;
    seen[i] = false;
  }

  rng_seed(&a, 999ULL);
  rng_seed(&b, 999ULL);
  rng_shuffle_size(&a, idx1, N);
  rng_shuffle_size(&b, idx2, N);

  bool moved = false;
  for (size_t i = 0; i < N; ++i) {
    CHECK(idx1[i] == idx2[i], "shuffle con misma semilla debe coincidir");
    CHECK(idx1[i] < N, "índice fuera de rango tras shuffle");
    if (idx1[i] < N) {
      CHECK(!seen[idx1[i]], "elemento duplicado tras shuffle");
      seen[idx1[i]] = true;
    }
    if (idx1[i] != i) {
      moved = true;
    }
  }
  CHECK(moved, "shuffle no permutó ningún elemento");
}

static void test_memory_and_arena(void) {
  CHECK(aligned_malloc_portable(0u, ML_DEFAULT_ALIGNMENT) == NULL,
        "aligned_malloc(0) debe devolver NULL");
  CHECK(aligned_malloc_portable(64u, 0u) == NULL,
        "alignment 0 debe devolver NULL");
  CHECK(aligned_malloc_portable(64u, 3u) == NULL,
        "alignment no potencia de 2 debe devolver NULL");
  CHECK(aligned_calloc_portable(SIZE_MAX, 2u, ML_DEFAULT_ALIGNMENT) == NULL,
        "overflow en aligned_calloc debe devolver NULL");

  double *buf = (double *)aligned_calloc_portable(128u, sizeof(double),
                                                  ML_DEFAULT_ALIGNMENT);
  CHECK(buf != NULL, "aligned_calloc_portable falló");
  if (buf != NULL) {
    CHECK(((uintptr_t)buf % ML_DEFAULT_ALIGNMENT) == 0u,
          "buffer no alineado a 64 bytes");
    for (size_t i = 0; i < 128u; ++i) {
      CHECK(buf[i] == 0.0, "aligned_calloc no inicializó a 0");
    }
    aligned_free_portable(buf);
  }

  arena_t arena;
  CHECK(!arena_init(&arena, 0u), "arena_init(0) debe fallar");
  CHECK(arena_init(&arena, 256u), "arena_init(256) debe funcionar");

  void *p1 = arena_alloc(&arena, 100u, ML_DEFAULT_ALIGNMENT);
  CHECK(p1 != NULL, "primera reserva en arena falló");
  CHECK(((uintptr_t)p1 % ML_DEFAULT_ALIGNMENT) == 0u,
        "p1 no alineado a 64 bytes");
  CHECK(arena_used(&arena) >= 100u, "arena_used debe reflejar p1");

  /* Fuerza crecimiento a un segundo bloque con alineación mayor */
  void *p2 = arena_calloc(&arena, 32u, sizeof(double), 128u);
  CHECK(p2 != NULL, "segunda reserva en arena falló");
  CHECK(((uintptr_t)p2 % 128u) == 0u, "p2 no alineado a 128 bytes");
  CHECK(arena.total_allocated > 256u, "la arena debió añadir un nuevo bloque");

  const size_t cap_after_growth = arena.total_allocated;
  const size_t peak_before_reset = arena.peak_used;

  arena_reset(&arena);
  CHECK(arena_used(&arena) == 0u, "arena_used debe ser 0 tras reset");
  CHECK(arena.peak_used == peak_before_reset,
        "peak_used debe conservarse tras reset");

  /* Reutiliza bloques ya existentes sin volver a pedir memoria */
  void *p3 = arena_alloc(&arena, 128u, ML_DEFAULT_ALIGNMENT);
  CHECK(p3 != NULL, "reserva tras reset falló");
  CHECK(arena.total_allocated == cap_after_growth,
        "arena no debió reservar nuevos bloques tras reset");

  arena_destroy(&arena);
  CHECK(arena.head == NULL && arena.total_allocated == 0u,
        "arena_destroy debe dejar el struct a cero");
}

static void check_matmul_case(uint32_t m, uint32_t k, uint32_t n,
                              uint64_t seed) {
  matrix *A = matrix_create(m, k);
  matrix *B = matrix_create(k, n);
  matrix *C = matrix_create(m, n);
  CHECK(A != NULL && B != NULL && C != NULL, "matrix_create falló en matmul");
  if (!A || !B || !C) {
    matrix_free(A);
    matrix_free(B);
    matrix_free(C);
    return;
  }

  rng_t rng;
  rng_seed(&rng, seed);
  matrix_fill_random_rng(A, -1.0, 1.0, &rng);
  matrix_fill_random_rng(B, -1.0, 1.0, &rng);

  CHECK(matrix_mult(A, B, C), "matrix_mult devolvió false");

  double max_err = 0.0;
  for (uint32_t i = 0; i < m; ++i) {
    const double *a_row = A->data + (size_t)i * k;
    for (uint32_t j = 0; j < n; ++j) {
      double ref = 0.0;
      for (uint32_t p = 0; p < k; ++p) {
        ref += a_row[p] * B->data[(size_t)p * n + j];
      }
      const double err = fabs(C->data[(size_t)i * n + j] - ref);
      if (err > max_err) {
        max_err = err;
      }
    }
  }
  CHECK(max_err < 1e-9, "error de matrix_mult supera tolerancia 1e-9");

  matrix_free(A);
  matrix_free(B);
  matrix_free(C);
}

static void test_matrix_ops(void) {
  /* Caso pequeño impar y caso grande que cruza MC/KC/NC y umbral OpenMP */
  check_matmul_case(7u, 11u, 5u, 101ULL);
  check_matmul_case(260u, 197u, 260u, 202ULL);

  /* Transpuesta y suma por filas */
  matrix *M = matrix_create(37u, 29u);
  matrix *Mt = matrix_create(29u, 37u);
  CHECK(M != NULL && Mt != NULL, "matrix_create falló en transpose");
  if (M && Mt) {
    rng_t rng;
    rng_seed(&rng, 303ULL);
    matrix_fill_random_rng(M, -5.0, 5.0, &rng);

    CHECK(matrix_transpose(M, Mt), "matrix_transpose falló");
    for (uint32_t r = 0; r < M->rows; ++r) {
      for (uint32_t c = 0; c < M->cols; ++c) {
        CHECK(matrix_get(Mt, c, r) == matrix_get(M, r, c),
              "valor incorrecto en matrix_transpose");
      }
    }

    matrix *sum_rows = matrix_sum_rows(M);
    CHECK(sum_rows != NULL && sum_rows->rows == 1u && sum_rows->cols == M->cols,
          "dimensiones incorrectas en matrix_sum_rows");
    if (sum_rows) {
      for (uint32_t c = 0; c < M->cols; ++c) {
        double ref = 0.0;
        for (uint32_t r = 0; r < M->rows; ++r) {
          ref += matrix_get(M, r, c);
        }
        CHECK(fabs(matrix_get(sum_rows, 0u, c) - ref) < 1e-10,
              "valor incorrecto en matrix_sum_rows");
      }
      matrix_free(sum_rows);
    }
  }
  matrix_free(M);
  matrix_free(Mt);
}

static void test_mlp_smoke(void) {
  const double x_vals[4][2] = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
  const double y_or_vals[4] = {0.0, 1.0, 1.0, 1.0};
  const double y_xor_vals[4] = {0.0, 1.0, 1.0, 0.0};

  matrix *X = matrix_create(4u, 2u);
  matrix *y_or = matrix_create(4u, 1u);
  matrix *y_xor = matrix_create(4u, 1u);
  CHECK(X != NULL && y_or != NULL && y_xor != NULL, "fallo creando dataset");
  if (!X || !y_or || !y_xor) {
    matrix_free(X);
    matrix_free(y_or);
    matrix_free(y_xor);
    return;
  }

  for (uint32_t i = 0; i < 4u; ++i) {
    matrix_set(X, i, 0u, x_vals[i][0]);
    matrix_set(X, i, 1u, x_vals[i][1]);
    matrix_set(y_or, i, 0u, y_or_vals[i]);
    matrix_set(y_xor, i, 0u, y_xor_vals[i]);
  }

  /* 1) Puerta OR (convexa) con reserva automática de pesos (NULL) */
  uint32_t or_layers[] = {2u, 1u};
  activations_t or_acts[] = {SIGMOID};
  model_conf_t or_mconf = {
      .num_layers = 2u, .layers = or_layers, .activations = or_acts};
  model_t or_model = {.conf = &or_mconf, .weights = NULL, .biases = NULL};
  training_conf_t or_tconf = {.model = &or_model,
                              .X = X,
                              .y = y_or,
                              .loss_function = BINARY_CROSS_ENTROPY,
                              .optimizer = ADAM,
                              .learning_rate = 0.1,
                              .epochs = 400u};

  training_config(&or_tconf);
  model_t *or_trained = model_fit();
  CHECK(or_trained != NULL, "model_fit (OR) devolvió NULL");
  if (or_trained) {
    matrix *preds = model_predict(or_trained, X);
    CHECK(preds != NULL, "model_predict (OR) devolvió NULL");
    if (preds) {
      for (uint32_t i = 0; i < 4u; ++i) {
        double p = matrix_get(preds, i, 0u);
        CHECK(isfinite(p), "predicción OR no finita");
        CHECK((p > 0.5) == (y_or_vals[i] > 0.5), "clasificación OR incorrecta");
      }
      matrix_free(preds);
    }
    model_free(or_trained);
  }

  /* 2) Puerta XOR (2-16-1, ReLU + Sigmoid) con inicialización determinista */
  uint32_t xor_layers[] = {2u, 16u, 1u};
  activations_t xor_acts[] = {RELU, SIGMOID};
  model_conf_t xor_mconf = {
      .num_layers = 3u, .layers = xor_layers, .activations = xor_acts};
  model_t xor_model = {.conf = &xor_mconf,
                       .weights = (matrix **)calloc(2u, sizeof(matrix *)),
                       .biases = (matrix **)calloc(2u, sizeof(matrix *))};

  CHECK(xor_model.weights != NULL && xor_model.biases != NULL,
        "calloc de parámetros XOR falló");
  if (xor_model.weights && xor_model.biases) {
    rng_t rng;
    rng_seed(&rng, 42ULL);
    for (size_t l = 0; l < 2u; ++l) {
      xor_model.weights[l] = matrix_create(xor_layers[l], xor_layers[l + 1u]);
      xor_model.biases[l] = matrix_create(1u, xor_layers[l + 1u]);
      double limit = sqrt(6.0 / (double)xor_layers[l]);
      matrix_fill_random_rng(xor_model.weights[l], -limit, limit, &rng);
      matrix_fill(xor_model.biases[l], 0.0);
    }

    training_conf_t xor_tconf = {.model = &xor_model,
                                 .X = X,
                                 .y = y_xor,
                                 .loss_function = BINARY_CROSS_ENTROPY,
                                 .optimizer = ADAM,
                                 .learning_rate = 0.03,
                                 .epochs = 600u};

    training_config(&xor_tconf);
    model_t *xor_trained = model_fit();
    CHECK(xor_trained != NULL, "model_fit (XOR) devolvió NULL");
    if (xor_trained) {
      matrix *preds = model_predict(xor_trained, X);
      CHECK(preds != NULL, "model_predict (XOR) devolvió NULL");
      if (preds) {
        for (uint32_t i = 0; i < 4u; ++i) {
          double p = matrix_get(preds, i, 0u);
          CHECK(isfinite(p), "predicción XOR no finita");
          CHECK((p > 0.5) == (y_xor_vals[i] > 0.5),
                "clasificación XOR incorrecta");
        }
        matrix_free(preds);
      }
      model_free(xor_trained);
    } else {
      model_free(&xor_model);
    }
  } else {
    model_free(&xor_model);
  }

  matrix_free(X);
  matrix_free(y_or);
  matrix_free(y_xor);
}

int main(void) {
  test_rng();
  test_memory_and_arena();
  test_matrix_ops();
  test_mlp_smoke();

  if (g_failures > 0) {
    fprintf(stderr, "test_core: %d fallos.\n", g_failures);
    return 1;
  }

  printf("test_core: OK\n");
  return 0;
}
