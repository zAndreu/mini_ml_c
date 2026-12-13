#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matrix.h"
#include "mini_ml.h"

static training_conf_t *train_conf = NULL;
static matrix **out = NULL;
static matrix **pre_activation = NULL;
static matrix **dWs = NULL;
static matrix **dbs = NULL;
static size_t buffer_layers = 0;

// Funciones de activacion
double relu(double x) { return (x > 0.0) ? x : 0.0; }

double relu_derivative(double x) { return (x > 0.0) ? 1.0 : 0.0; }

double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

double sigmoid_derivative(double x) {
  double aux = sigmoid(x);
  return (aux * (1.0 - aux));
}

static inline void apply_relu(const matrix *src, matrix *dst) {
  const size_t total = (size_t)src->rows * src->cols;
  const double *s = src->data;
  double *d = dst->data;

  for (size_t i = 0; i < total; i++) {
    double val = s[i];
    d[i] = (val > 0.0) ? val : 0.0;
  }
}

static inline void apply_sigmoid(const matrix *src, matrix *dst) {
  const size_t total = (size_t)src->rows * src->cols;
  const double *s = src->data;
  double *d = dst->data;

  for (size_t i = 0; i < total; i++) {
    d[i] = 1.0 / (1.0 + exp(-s[i]));
  }
}

static inline void compute_dZ_relu(const matrix *delta, const matrix *Z,
                                   matrix *dZ) {
  const size_t total = (size_t)Z->rows * Z->cols;
  const double *restrict p_delta = delta->data;
  const double *restrict p_Z = Z->data;
  double *restrict p_dZ = dZ->data;

  for (size_t i = 0; i < total; i++) {
    double deriv = (p_Z[i] > 0.0) ? 1.0 : 0.0;
    p_dZ[i] = p_delta[i] * deriv;
  }
}

static inline void compute_dZ_sigmoid(const matrix *delta, const matrix *Z,
                                      matrix *dZ) {
  const size_t total = (size_t)Z->rows * Z->cols;
  const double *restrict p_delta = delta->data;
  const double *restrict p_Z = Z->data;
  double *restrict p_dZ = dZ->data;

  for (size_t i = 0; i < total; i++) {
    double sig = 1.0 / (1.0 + exp(-p_Z[i]));
    double deriv = sig * (1.0 - sig);
    if (!isfinite(deriv)) {
      deriv = 0.0;
    }
    p_dZ[i] = p_delta[i] * deriv;
  }
}

static inline void compute_db(const matrix *dZ, matrix *db) {
  const uint32_t rows = dZ->rows;
  const uint32_t cols = dZ->cols;
  const double *restrict p_dZ = dZ->data;
  double *restrict p_db = db->data;

  memset(p_db, 0, (size_t)cols * sizeof(double));

  for (uint32_t r = 0; r < rows; r++) {
    const size_t offset = (size_t)r * cols;
    for (uint32_t c = 0; c < cols; c++) {
      p_db[c] += p_dZ[offset + c];
    }
  }
}

// Funciones de perdida
static double compute_mse_and_derivative(const matrix *y_true,
                                         const matrix *y_pred, matrix *deriv) {
  const size_t total = (size_t)y_true->rows * y_true->cols;
  const double *restrict p_true = y_true->data;
  const double *restrict p_pred = y_pred->data;
  double *restrict p_deriv = deriv->data;

  double total_loss = 0.0;
  const double scale = 2.0 / (double)total;

  for (size_t i = 0; i < total; i++) {
    double diff = p_pred[i] - p_true[i];
    total_loss += diff * diff;
    p_deriv[i] = scale * diff;
  }

  return total_loss / (double)total;
}

static double compute_bce_and_derivative(const matrix *y_true,
                                         const matrix *y_pred, matrix *deriv) {
  const size_t total = (size_t)y_true->rows * y_true->cols;
  const double *restrict p_true = y_true->data;
  const double *restrict p_pred = y_pred->data;
  double *restrict p_deriv = deriv->data;

  const double epsilon = 1e-15;
  const double scale = 1.0 / (double)total;
  double total_loss = 0.0;

  for (size_t i = 0; i < total; i++) {
    double yt = p_true[i];
    double yp = p_pred[i];

    if (yp < epsilon) {
      yp = epsilon;
    }
    if (yp > 1.0 - epsilon) {
      yp = 1.0 - epsilon;
    }

    total_loss += yt * log(yp) + (1.0 - yt) * log(1.0 - yp);

    double denom = yp * (1.0 - yp);
    if (denom < epsilon) {
      denom = epsilon;
    }

    p_deriv[i] = scale * ((yp - yt) / denom);
  }

  return -total_loss / (double)total;
}

double mean_squared_error(matrix *y_true, matrix *y_pred) {
  if (y_true == NULL || y_pred == NULL) {
    return 0.0;
  }
  const size_t total = (size_t)y_true->rows * y_true->cols;
  const double *restrict p_true = y_true->data;
  const double *restrict p_pred = y_pred->data;
  double loss = 0.0;

  for (size_t i = 0; i < total; i++) {
    double diff = p_pred[i] - p_true[i];
    loss += diff * diff;
  }
  return loss / (double)total;
}

matrix *mean_squared_error_derivative(matrix *y_true, matrix *y_pred) {
  if (y_true == NULL || y_pred == NULL) {
    return NULL;
  }
  matrix *derivative = matrix_create(y_true->rows, y_true->cols);
  if (derivative == NULL) {
    return NULL;
  }
  compute_mse_and_derivative(y_true, y_pred, derivative);
  return derivative;
}

double binary_cross_entropy(matrix *y_true, matrix *y_pred) {
  if (y_true == NULL || y_pred == NULL) {
    return 0.0;
  }
  const size_t total = (size_t)y_true->rows * y_true->cols;
  const double *restrict p_true = y_true->data;
  const double *restrict p_pred = y_pred->data;
  const double epsilon = 1e-15;
  double loss = 0.0;

  for (size_t i = 0; i < total; i++) {
    double yt = p_true[i];
    double yp = p_pred[i];
    if (yp < epsilon) {
      yp = epsilon;
    }
    if (yp > 1.0 - epsilon) {
      yp = 1.0 - epsilon;
    }
    loss += yt * log(yp) + (1.0 - yt) * log(1.0 - yp);
  }

  return -loss / (double)total;
}

matrix *binary_cross_entropy_derivative(matrix *y_true, matrix *y_pred) {
  if (y_true == NULL || y_pred == NULL) {
    return NULL;
  }
  matrix *derivative = matrix_create(y_true->rows, y_true->cols);
  if (derivative == NULL) {
    return NULL;
  }
  compute_bce_and_derivative(y_true, y_pred, derivative);
  return derivative;
}

static void free_buffers(void) {
  for (size_t layer_idx = 0; layer_idx < buffer_layers; layer_idx++) {
    if (out != NULL && out[layer_idx] != NULL) {
      matrix_free(out[layer_idx]);
      out[layer_idx] = NULL;
    }
    if (pre_activation != NULL && pre_activation[layer_idx] != NULL) {
      matrix_free(pre_activation[layer_idx]);
      pre_activation[layer_idx] = NULL;
    }
    if (dWs != NULL && dWs[layer_idx] != NULL) {
      matrix_free(dWs[layer_idx]);
      dWs[layer_idx] = NULL;
    }
    if (dbs != NULL && dbs[layer_idx] != NULL) {
      matrix_free(dbs[layer_idx]);
      dbs[layer_idx] = NULL;
    }
  }
  if (out != NULL) {
    free(out);
    out = NULL;
  }
  if (pre_activation != NULL) {
    free(pre_activation);
    pre_activation = NULL;
  }
  if (dWs != NULL) {
    free(dWs);
    dWs = NULL;
  }
  if (dbs != NULL) {
    free(dbs);
    dbs = NULL;
  }
  buffer_layers = 0;
}

static bool allocate_buffers(size_t layer_count) {
  if (buffer_layers == layer_count && out != NULL) {
    return true;
  }

  free_buffers();
  out = calloc(layer_count, sizeof(*out));
  pre_activation = calloc(layer_count, sizeof(*pre_activation));
  dWs = calloc(layer_count, sizeof(*dWs));
  dbs = calloc(layer_count, sizeof(*dbs));
  if (out == NULL || pre_activation == NULL || dWs == NULL || dbs == NULL) {
    free_buffers();
    return false;
  }
  buffer_layers = layer_count;
  return true;
}

static void allocate_memory(void) {
  if (train_conf == NULL) {
    fprintf(stderr,
            "Error: No se estableció una configuración de entrenamiento.\n");
    return;
  }

  if (train_conf->model == NULL) {
    return;
  }

  if (train_conf->model->conf == NULL ||
      train_conf->model->conf->num_layers < 2) {
    fprintf(stderr, "Error: Configuración de modelo inválida para la "
                    "asignación de memoria.\n");
    return;
  }

  size_t layer_count = train_conf->model->conf->num_layers - 1;
  if (!allocate_buffers(layer_count)) {
    fprintf(stderr, "Error: No se pudo asignar la memoria para los buffers de "
                    "trabajo del modelo.\n");
    return;
  }

  if (train_conf->model->weights == NULL || train_conf->model->biases == NULL) {
    model_t *model = train_conf->model;
    if (model->weights == NULL) {
      model->weights = calloc(layer_count, sizeof(matrix *));
    }
    if (model->biases == NULL) {
      model->biases = calloc(layer_count, sizeof(matrix *));
    }
    if (model->weights == NULL || model->biases == NULL) {
      fprintf(stderr, "Error: No se pudo asignar memoria para los pesos y "
                      "sesgos del modelo.\n");
      return;
    }
    for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
      uint32_t input_size = model->conf->layers[layer_idx];
      uint32_t output_size = model->conf->layers[layer_idx + 1];

      if (model->weights[layer_idx] == NULL) {
        model->weights[layer_idx] = matrix_create(input_size, output_size);
        if (model->weights[layer_idx] == NULL) {
          fprintf(stderr,
                  "Error: No se pudo asignar memoria para la matriz de pesos "
                  "de la capa %zu.\n",
                  layer_idx);
          return;
        }
        double limit = sqrt(6.0 / (double)input_size);
        matrix_fill_random(model->weights[layer_idx], -limit, limit);
      }

      if (model->biases[layer_idx] == NULL) {
        model->biases[layer_idx] = matrix_create(1, output_size);
        if (model->biases[layer_idx] == NULL) {
          fprintf(stderr,
                  "Error: No se pudo asignar memoria para la matriz de sesgos "
                  "de la capa %zu.\n",
                  layer_idx);
          return;
        }
        matrix_fill(model->biases[layer_idx], 0.0);
      }
    }
  }
}

void training_config(training_conf_t *config) {
  if (config == NULL) {
    fprintf(stderr,
            "Error: Configuración de entrenamiento no puede ser NULL.\n");
    return;
  }

  if (train_conf != config) {
    free_buffers();
  }
  train_conf = config;
}

static matrix *model_forward(matrix *X) {
  if (train_conf == NULL || train_conf->model == NULL || X == NULL) {
    fprintf(stderr,
            "Error: No se puede realizar la predicción sin una configuración "
            "de entrenamiento válida, un modelo válido o datos de entrada.\n");
    return NULL;
  }

  model_t *model = train_conf->model;
  if (model->conf == NULL || model->conf->num_layers < 2) {
    fprintf(stderr,
            "Error: Configuración de modelo inválida para la predicción.\n");
    return NULL;
  }

  size_t layer_count = model->conf->num_layers - 1;
  if (!allocate_buffers(layer_count)) {
    fprintf(stderr, "Error: No se pudo asignar la memoria para los buffers de "
                    "trabajo del modelo.\n");
    return NULL;
  }

  for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
    matrix_free(out[layer_idx]);
    matrix_free(pre_activation[layer_idx]);
    out[layer_idx] = NULL;
    pre_activation[layer_idx] = NULL;
  }

  matrix *current_input = X;

  for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
    matrix *z =
        matrix_create(current_input->rows, model->weights[layer_idx]->cols);
    if (z == NULL ||
        !matrix_mult(current_input, model->weights[layer_idx], z) ||
        !matrix_add_row_vector(z, model->biases[layer_idx])) {
      matrix_free(z);
      return NULL;
    }

    pre_activation[layer_idx] = z;
    matrix *activated = matrix_create(z->rows, z->cols);
    if (activated == NULL) {
      return NULL;
    }

    if (model->conf->activations[layer_idx] == RELU) {
      apply_relu(z, activated);
    } else if (model->conf->activations[layer_idx] == SIGMOID) {
      apply_sigmoid(z, activated);
    } else {
      fprintf(stderr, "Error: Función de activación desconocida.\n");
    }

    current_input = activated;
    out[layer_idx] = activated;
  }

  return current_input;
}

static double model_loss(matrix *y_true, matrix *y_pred,
                         matrix *loss_derivative) {
  if (train_conf == NULL) {
    fprintf(stderr,
            "Error: No se estableció una configuración de entrenamiento.\n");
    return -1.0;
  }

  double loss = 0.0;
  if (train_conf->loss_function == MEAN_SQUARED_ERROR) {
    loss = compute_mse_and_derivative(y_true, y_pred, loss_derivative);
  } else if (train_conf->loss_function == BINARY_CROSS_ENTROPY) {
    loss = compute_bce_and_derivative(y_true, y_pred, loss_derivative);
  } else {
    fprintf(stderr, "Error: Función de pérdida desconocida.\n");
    return -1.0;
  }

  return loss;
}

static void model_backward(matrix *loss_derivative) {
  if (train_conf == NULL || train_conf->model == NULL) {
    fprintf(stderr,
            "Error: No se puede realizar la retropropagación sin una "
            "configuración de entrenamiento válida o un modelo válido.\n");
    return;
  }

  if (loss_derivative == NULL || train_conf->model->conf == NULL ||
      train_conf->model->conf->num_layers < 2) {
    fprintf(
        stderr,
        "Error: Configuración de modelo inválida para la retropropagación.\n");
    return;
  }

  size_t layer_count = train_conf->model->conf->num_layers - 1;
  bool owns_loss_derivative = false;
  for (size_t layer_idx = layer_count; layer_idx-- > 0;) {
    matrix *current_weight = train_conf->model->weights[layer_idx];
    matrix *z = pre_activation[layer_idx];
    matrix *dZ = matrix_create(loss_derivative->rows, loss_derivative->cols);
    if (dZ == NULL) {
      return;
    }

    if (train_conf->model->conf->activations[layer_idx] == RELU) {
      compute_dZ_relu(loss_derivative, z, dZ);
    } else {
      compute_dZ_sigmoid(loss_derivative, z, dZ);
    }

    matrix *layer_input = layer_idx == 0 ? train_conf->X : out[layer_idx - 1];
    matrix *input_transposed =
        matrix_create(layer_input->cols, layer_input->rows);
    if (input_transposed == NULL ||
        !matrix_transpose(layer_input, input_transposed)) {
      matrix_free(input_transposed);
      matrix_free(dZ);
      return;
    }

    matrix_free(dWs[layer_idx]);
    dWs[layer_idx] = matrix_create(input_transposed->rows, dZ->cols);
    matrix_mult(input_transposed, dZ, dWs[layer_idx]);

    matrix_free(dbs[layer_idx]);
    dbs[layer_idx] = matrix_create(1, dZ->cols);
    compute_db(dZ, dbs[layer_idx]);

    matrix_free(input_transposed);

    if (layer_idx > 0) {
      matrix *weight_transposed =
          matrix_create(current_weight->cols, current_weight->rows);
      matrix *next_loss_derivative =
          matrix_create(loss_derivative->rows, current_weight->rows);
      if (weight_transposed == NULL || next_loss_derivative == NULL ||
          !matrix_transpose(current_weight, weight_transposed) ||
          !matrix_mult(dZ, weight_transposed, next_loss_derivative)) {
        matrix_free(weight_transposed);
        matrix_free(next_loss_derivative);
        matrix_free(dZ);
        return;
      }
      matrix_free(weight_transposed);
      if (owns_loss_derivative) {
        matrix_free(loss_derivative);
      }
      matrix_free(dZ);
      loss_derivative = next_loss_derivative;
      owns_loss_derivative = true;
    } else {
      matrix_free(dZ);
    }
  }
  if (owns_loss_derivative) {
    matrix_free(loss_derivative);
  }
}

static inline void sgd_update_inplace(matrix *param, const matrix *grad,
                                      double lr) {
  const size_t total = (size_t)param->rows * param->cols;
  double *restrict p = param->data;
  const double *restrict g = grad->data;

  for (size_t i = 0; i < total; i++) {
    p[i] -= lr * g[i];
  }
}

static void model_optimize(void) {
  if (train_conf == NULL || train_conf->model == NULL) {
    fprintf(stderr,
            "Error: Modelo o configuración de entrenamiento no validos.\n");
    return;
  }

  if (train_conf->learning_rate <= 0.0) {
    fprintf(stderr, "Error: La tasa de aprendizaje debe ser positiva.\n");
    return;
  }

  size_t num_layers = train_conf->model->conf->num_layers;
  if (train_conf->optimizer == SGD) {
    for (size_t layer_idx = 0; layer_idx < (num_layers - 1); layer_idx++) {
      matrix *weight = train_conf->model->weights[layer_idx];
      matrix *bias = train_conf->model->biases[layer_idx];
      matrix *dW = dWs[layer_idx];
      matrix *db = dbs[layer_idx];

      if (weight != NULL && dW != NULL) {
        sgd_update_inplace(weight, dW, train_conf->learning_rate);
      }
      if (bias != NULL && db != NULL) {
        sgd_update_inplace(bias, db, train_conf->learning_rate);
      }

      matrix_free(dW);
      matrix_free(db);
      dWs[layer_idx] = NULL;
      dbs[layer_idx] = NULL;
    }
  } else if (train_conf->optimizer == ADAM) {
    /* TODO: Implementar el optimizador ADAM
     * Se necesitan las dos betas y el epsilon: b1 = 0.9, b2 = 0.999, epsilon =
     * 1e-8 Dos buffers m y v Y un contador de iteraciones t
     */
    fprintf(stderr, "Error: ADAM optimizer is not implemented yet.\n");
    abort();
  } else {
    fprintf(stderr, "Error: Optimizador no válido.\n");
  }
}

model_t *model_fit(void) {
  if (train_conf == NULL || train_conf->model == NULL ||
      train_conf->X == NULL || train_conf->y == NULL) {
    fprintf(
        stderr,
        "Error: Configuración de entrenamiento, datos o modelo no válidos.\n");
    free_buffers();
    train_conf = NULL;
    return NULL;
  }

  allocate_memory();

  uint32_t epochs = train_conf->epochs;
  uint32_t print_interval = (epochs >= 10) ? (epochs / 10) : 1;

  for (uint32_t epoch = 0; epoch < epochs; epoch++) {
    matrix *predictions = model_forward(train_conf->X);
    if (predictions == NULL) {
      fprintf(stderr, "Error: La predicción falló durante el entrenamiento.\n");
      free_buffers();
      train_conf = NULL;
      return NULL;
    }

    matrix *loss_derivative =
        matrix_create(predictions->rows, predictions->cols);
    if (loss_derivative == NULL) {
      fprintf(
          stderr,
          "Error: No se pudo asignar memoria para la derivada de pérdida.\n");
      free_buffers();
      train_conf = NULL;
      return NULL;
    }

    double loss = model_loss(train_conf->y, predictions, loss_derivative);
    if (epoch % print_interval == 0 || epoch == epochs - 1) {
      printf("Epoch %u/%u - Loss: %.6f\n", epoch + 1, epochs, loss);
    }

    model_backward(loss_derivative);
    model_optimize();

    matrix_free(loss_derivative);
  }

  model_t *trained_model = train_conf->model;
  free_buffers();
  train_conf = NULL;
  return trained_model;
}

matrix *model_predict(model_t *my_model, matrix *X) {
  if (my_model == NULL || my_model->conf == NULL || my_model->weights == NULL ||
      my_model->biases == NULL || X == NULL) {
    return NULL;
  }

  size_t layer_count = my_model->conf->num_layers - 1;
  matrix *current_input = X;
  matrix *previous_output = NULL;

  for (size_t layer_idx = 0; layer_idx < layer_count; layer_idx++) {
    matrix *output =
        matrix_create(current_input->rows, my_model->weights[layer_idx]->cols);

    if (output == NULL ||
        !matrix_mult(current_input, my_model->weights[layer_idx], output) ||
        !matrix_add_row_vector(output, my_model->biases[layer_idx])) {
      matrix_free(output);
      if (previous_output != NULL) {
        matrix_free(previous_output);
      }
      return NULL;
    }

    if (my_model->conf->activations[layer_idx] == RELU) {
      apply_relu(output, output);
    } else {
      apply_sigmoid(output, output);
    }

    if (previous_output != NULL) {
      matrix_free(previous_output);
    }

    previous_output = output;
    current_input = output;
  }

  return previous_output;
}

void model_free(model_t *model) {
  if (model == NULL) {
    return;
  }

  if (model->weights != NULL) {
    if (model->conf != NULL && model->conf->num_layers > 1) {
      for (size_t layer_idx = 0; layer_idx < model->conf->num_layers - 1;
           layer_idx++) {
        if (model->weights[layer_idx] != NULL) {
          matrix_free(model->weights[layer_idx]);
        }
      }
    }
    free(model->weights);
    model->weights = NULL;
  }

  if (model->biases != NULL) {
    if (model->conf != NULL && model->conf->num_layers > 1) {
      for (size_t layer_idx = 0; layer_idx < model->conf->num_layers - 1;
           layer_idx++) {
        if (model->biases[layer_idx] != NULL) {
          matrix_free(model->biases[layer_idx]);
        }
      }
    }
    free(model->biases);
    model->biases = NULL;
  }
} // End of file
