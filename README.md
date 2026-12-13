# mini_ml_c

`mini_ml_c` es un proyecto educativo escrito en C para implementar desde cero los
fundamentos del aprendizaje automático. El repositorio combina operaciones de
álgebra lineal con matrices y una API inicial para definir, entrenar y ejecutar
redes neuronales.

El objetivo principal es entender la implementación interna de modelos,
funciones de activación, funciones de pérdida, retropropagación y optimización,
sin depender de librerías externas de machine learning.

## Características

- Matrices de `double` creadas dinámicamente y alineadas en memoria.
- Operaciones básicas: suma, resta, producto escalar, producto matricial,
  transpuesta, producto de Hadamard y operaciones por filas.
- Inicialización de matrices con valores constantes o aleatorios.
- Multiplicación matricial optimizada por bloques y paralelizada con OpenMP.
- Red neuronal configurable por número de capas y neuronas por capa.
- Activaciones ReLU y sigmoid.
- Pérdidas MSE y binary cross-entropy.
- Retropropagación mediante gradientes de pesos y sesgos.
- Cálculo directo de pérdidas y sus derivadas durante el entrenamiento para
  reducir asignaciones temporales.
- Rutas internas optimizadas para activaciones, gradientes y actualización de
  parámetros mediante recorridos lineales sobre los buffers alineados.
- Optimizador SGD implementado.
- Ejemplos de regresión lineal, regresión lineal múltiple, clasificación
  logística y XOR.

## Estructura del proyecto

```text
.
├── include/
│   ├── matrix.h       # API pública de matrices
│   └── mini_ml.h      # API pública del modelo neuronal
├── src/
│   ├── main.c         # Programa principal: donde se prueban los tests
│   ├── matrix.c       # Implementación de matrices y operaciones
│   └── mini_ml.c      # Activaciones, pérdidas, entrenamiento y predicción
├── test/
│   ├── test_scalar.c
│   ├── test_linear_matrix.c
│   ├── test_multi_linear_matrix.c
│   ├── test_logistic_matrix.c
│   ├── test_neuronal_network.c
│   └── test_nn_funciones.c
├── Makefile
├── LICENSE
└── cosas-por-hacer.txt
```

## API de matrices

Las matrices se representan con `matrix`, que almacena el número de filas, el
número de columnas y un buffer alineado de valores `double`.

```c
matrix *m = matrix_create(2, 3);
matrix_fill(m, 1.0);
matrix_set(m, 0, 1, 7.5);
double value = matrix_get(m, 0, 1);
matrix_print(m);
matrix_free(m);
```

Las operaciones principales están declaradas en `include/matrix.h`:

- `matrix_add`, `matrix_sub`
- `matrix_mult_scalar`, `matrix_mult`
- `matrix_transpose`
- `matrix_hadamard`
- `matrix_sum`, `matrix_mean`, `matrix_sum_rows`
- `matrix_add_row_vector`
- `matrix_apply_function`

## API de machine learning

El modelo se configura indicando el tamaño de cada capa y la activación de cada
transición. Por ejemplo, una red para XOR con dos entradas, cuatro neuronas
ocultas y una salida puede representarse así:

```c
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
    .optimizer = SGD,
    .learning_rate = 0.1,
    .epochs = 6000,
};

training_config(&training);
model_t *trained = model_fit();
matrix *predictions = model_predict(trained, X);
```

Es importante liberar los resultados y recursos:

```c
matrix_free(predictions);
model_free(trained);
matrix_free(X);
matrix_free(y);
```

Los pesos se inicializan con una distribución uniforme basada en Xavier/Glorot,
según el tamaño de la entrada de cada capa. Las matrices de sesgo comienzan con
ceros.

## Compilación y ejecución

Requisitos:

- GCC compatible con C11.
- OpenMP para la multiplicación paralela.
- Linux, macOS u otro entorno con soporte para `aligned_alloc`.

Para compilar y ejecutar el programa principal:

```sh
make
make run
```

El binario generado es `bin/test`. Actualmente `src/main.c` crea dos matrices de
`8192 x 8192`, las llena con valores aleatorios y mide su multiplicación.

Para limpiar los archivos generados:

```sh
make clean
```

Cada archivo de `test/` contiene un programa independiente. Por ejemplo:

```sh
gcc -Wall -Wextra -Wpedantic -std=c11 -Iinclude \
    src/matrix.c src/mini_ml.c test/test_nn_funciones.c \
    -fopenmp -lm -o bin/test_nn_funciones

./bin/test_nn_funciones
```

Los otros ejemplos se pueden compilar sustituyendo
`test/test_nn_funciones.c` por el archivo deseado.

## Estado actual

El proyecto está en desarrollo activo y es principalmente una base experimental
y educativa. Entre las mejoras previstas están:

- Implementar el optimizador Adam.
- Generalizar las funciones para más tipos de modelos.
- Separar optimizadores, pérdidas, activaciones, inicialización y regularización
  en módulos independientes.
- Añadir soporte de regresión lineal y logística de forma más uniforme.
- Incorporar un sistema de pruebas reproducible que compile todos los ejemplos.

El optimizador Adam aparece en la API como `ADAM`, pero todavía no está
implementado en `src/mini_ml.c`.

## Licencia

Este proyecto se distribuye bajo la licencia MIT. Consulta el archivo `LICENSE`
para más información.
