# mini_ml_c

Librería de álgebra lineal y redes neuronales escrita desde cero en C11, sin
dependencias externas de machine learning. El proyecto implementa y documenta en
bajo nivel la gestión de memoria alineada, la multiplicación matricial por
bloques con OpenMP, la retropropagación y los optimizadores de primer orden.

## Características (v1.1.0)

Memoria y utilidades de bajo nivel (include/memory.h, src/memory.c): reserva/liberación alineada portable a 64 bytes (posix_memalign, _aligned_malloc, aligned_alloc) con comprobación de overflow y arena allocator por bloques con arena_reset y registro de pico de uso (peak_used).

PRNG determinista (include/rng.h, src/rng.c): generador xoshiro256** inicializado con splitmix64, derivación de streams (rng_derive), distribución uniforme y shuffle Fisher-Yates sin sesgo.

### Álgebra lineal (`include/matrix.h`, `src/matrix.c`)

- Matrices dinámicas de `double` con buffers alineados a 64 bytes
  (`aligned_alloc`) y punteros `restrict`.
- Multiplicación matricial bloqueada (`MR=6`, `NR=32`, `KC=192`, `MC=192`,
  `NC=256`) y transpuesta por tiles (`32x32`), paralelizadas con OpenMP.
- Operaciones elemento a elemento (`matrix_add`, `matrix_sub`,
  `matrix_hadamard`, `matrix_mult_scalar`), producto matricial y transpuesta.
- Utilidades y reducciones: `matrix_sum`, `matrix_mean`, `matrix_sum_rows`,
  `matrix_add_row_vector`, `matrix_apply_function`, `matrix_copy`,
  `matrix_print` y `matrix_size`.
- Inicialización constante o aleatoria (`splitmix64` con contador atómico
  `_Atomic`).

### Redes neuronales (`include/mini_ml.h`, `src/mini_ml.c`)

- Red MLP configurable en número de capas, neuronas por capa y activación por
  capa oculta/salida.
- Activaciones `RELU` y `SIGMOID` con rutas internas vectorizables sobre buffers
  contiguos.
- Funciones de pérdida `MEAN_SQUARED_ERROR` y `BINARY_CROSS_ENTROPY` con cálculo
  conjunto de pérdida y derivada para reducir reservas temporales durante el
  entrenamiento.
- Buffers preasignados para forward, backward y estados del optimizador a lo
  largo de las épocas.
- Optimizadores `SGD` y `ADAM` (`beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-8`,
  con corrección de sesgo).
- Inicialización de pesos **He (Kaiming) uniforme**
  ($\pm\sqrt{6 / \text{fan\_in}}$) y sesgos inicializados a `0.0`.
- Ejemplos independientes de regresión lineal, regresión lineal múltiple,
  clasificación logística y red neuronal (XOR).

## Estructura del proyecto

```text
.
├── include/
│   ├── matrix.h                 # API pública de matrices
│   ├── mini_ml.h                # API pública del modelo neuronal
│   ├── matrix.c                 # Operaciones matriciales y kernels bloqueados
│   └── rng.h
├── src/
│   ├── main.c                   # Punto de entrada / prueba de multiplicación
│   ├── matrix.c                 # Operaciones matriciales y kernels bloqueados
│   ├── mini_ml.c                # Activaciones, pérdidas, backprop y optimizadores
│   ├── memory.c
│   └── rng.c
├── test/
│   ├── test_scalar.c
│   ├── test_linear_matrix.c
│   ├── test_multi_linear_matrix.c
│   ├── test_logistic_matrix.c
│   ├── test_neuronal_network.c
│   ├── test_nn_funciones.c
│   └── test_score.c
├── CMakeLists.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Compilación y ejecución

### Requisitos

- CMake >= 3.16.
- Compilador compatible con C11 (`GCC` o `Clang`).
- OpenMP para compilación paralela (`ML_OPENMP=ON`).
- Entorno compatible con `aligned_alloc` y reducciones de arrays de OpenMP 4.5+
  (Linux / glibc).

### Programa principal

```sh
cmake -B build
cmake --build build -j
./build/main
```

Compila y ejecuta `build/main` (en `v1.0.0`, `src/main.c` crea dos matrices de
`8192 x 8192`, las llena con valores aleatorios y mide su multiplicación).

### Opciones de CMake

| Opción         | Valor por defecto | Descripción                                                                                                                      |
| -------------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `ML_OPENMP`    | `ON`              | Habilita paralelismo con OpenMP.                                                                                                 |
| `ML_SANITIZE`  | `OFF`             | Compila con `-g -O0 -fno-omit-frame-pointer` y AddressSanitizer + UndefinedBehaviorSanitizer (desactiva OpenMP automáticamente). |
| `ML_NATIVE`    | `ON`              | Añade `-march=native` en compilación release.                                                                                    |
| `ML_USE_FLOAT` | `OFF`             | Define `ML_USE_FLOAT` (preparado para futuro soporte de `float`;                                                                 |

### Modo depuración (Sanitizers)

Usar un directorio de compilación separado evita mezclar objetos con flags
distintas:

```sh
cmake -B build-san -DML_SANITIZE=ON
cmake --build build-san -j
./build-san/main
```

### Tests y ejemplos

Cada archivo de `test/` se registra como un ejecutable independiente en CTest:

```sh
# Compilar y ejecutar un único test
cmake --build build --target test_core -j
ctest --test-dir build -R '^test_core$' --output-on-failure

# Ejecutar un test con sanitizers
cmake --build build-san --target test_core -j
./build-san/test_core

# Ejecutar toda la batería de tests
ctest --test-dir build --output-on-failure
```

Sustituye `test_core` por cualquiera de los targets disponibles:
`test_scalar`, `test_linear_matrix`, `test_multi_linear_matrix`,
`test_logistic_matrix`, `test_neuronal_network` o `test_nn_funciones`.

### Integración con LSP (`compile_commands.json`)

CMake exporta `build/compile_commands.json` de forma nativa. Si tu editor lo
busca en la raíz del repositorio, puedes enlazarlo una sola vez:

```sh
ln -s build/compile_commands.json compile_commands.json
```

### Limpieza

Elimina los directorios de compilación generados:

```sh
rm -rf build build-san
```

## Referencia rápida de API

### Matrices (`include/matrix.h`)

| Categoría                | Funciones                                                                                                                       |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| Ciclo de vida            | `matrix_create`, `matrix_free`                                                                                                  |
| Acceso e inicialización  | `matrix_get`, `matrix_set`, `matrix_fill`, `matrix_fill_random`, `matrix_copy`                                                  |
| Álgebra lineal           | `matrix_add`, `matrix_sub`, `matrix_mult_scalar`, `matrix_mult`, `matrix_transpose`, `matrix_hadamard`                          |
| Reducciones y utilidades | `matrix_sum_rows`, `matrix_add_row_vector`, `matrix_apply_function`, `matrix_sum`, `matrix_mean`, `matrix_print`, `matrix_size` |

```c
#include "matrix.h"

matrix *m = matrix_create(2, 3);
matrix_fill(m, 1.0);
matrix_set(m, 0, 1, 7.5);

double value = matrix_get(m, 0, 1);
matrix_print(m);

matrix_free(m);
```

### Redes neuronales (`include/mini_ml.h`)

- **Tipos:** `activations_t` (`RELU`, `SIGMOID`), `loss_t`
  (`MEAN_SQUARED_ERROR`, `BINARY_CROSS_ENTROPY`), `optimizer_t` (`SGD`, `ADAM`),
  `model_conf_t`, `model_t`, `training_conf_t`.
- **Activaciones:** `relu`, `relu_derivative`, `sigmoid`, `sigmoid_derivative`.
- **Pérdidas:** `mean_squared_error`, `mean_squared_error_derivative`,
  `binary_cross_entropy`, `binary_cross_entropy_derivative`.
- **Entrenamiento e inferencia:** `training_config`, `model_fit`,
  `model_predict`, `model_free`.

Ejemplo mínimo de entrenamiento sobre XOR:

```c
#include "matrix.h"
#include "mini_ml.h"

/* X: (4 x 2), y: (4 x 1) ya creadas y rellenadas */
uint32_t layers[] = {2, 4, 1};
activations_t activations[] = {RELU, SIGMOID};

model_conf_t model_conf = {
    .num_layers = 3,
    .layers = layers,
    .activations = activations,
};

model_t model = {
    .conf = &model_conf,
    .weights = NULL,
    .biases = NULL,
};

training_conf_t training = {
    .model = &model,
    .X = X,
    .y = y,
    .loss_function = BINARY_CROSS_ENTROPY,
    .optimizer = ADAM, /* SGD o ADAM */
    .learning_rate = 0.01,
    .epochs = 6000,
};

training_config(&training);
model_t *trained = model_fit();
matrix *predictions = model_predict(trained, X);

/* model_free libera los pesos y sesgos, no el struct model_t */
matrix_free(predictions);
model_free(trained);
matrix_free(X);
matrix_free(y);
```

## Licencia

Distribuido bajo licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más
información.
