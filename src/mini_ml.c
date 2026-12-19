#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "matrix.h"
#include "mini_ml.h"

static training_conf_t *train_conf = NULL;
static matrix **out = NULL;               // Salidas de cada capa (A_l)
static matrix **pre_activation = NULL;    // Pre-activaciones de cada capa (Z_l)
static matrix **dWs = NULL;               // Gradientes de pesos
static matrix **dbs = NULL;               // Gradientes de sesgos
static matrix **dZs = NULL;               // Deltas de error por capa
static matrix **transposed_inputs = NULL; // Entradas transpuestas para dW
static matrix **transposed_weights =
    NULL;                      // Pesos transpuestos para propagación
static matrix **deltas = NULL; // Búfer doble para propagación hacia atrás
static matrix *loss_derivative_buf =
    NULL; // Búfer reservado para derivada de pérdida

// Búferes estáticos para el optimizador ADAM
static matrix **m_Ws = NULL; // Primer momento para pesos
static matrix **v_Ws = NULL; // Segundo momento para pesos
static matrix **m_bs = NULL; // Primer momento para sesgos
static matrix **v_bs = NULL; // Segundo momento para sesgos
static uint32_t adam_t = 0;  // Contador de pasos (t)

static size_t buffer_layers = 0;
static uint32_t buffer_batch_size = 0;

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
  const double *restrict s = src->data;
  double *restrict d = dst->data;

#pragma omp parallel for schedule(static) if (total > 1024)
  for (size_t i = 0; i < total; i++) {
    double val = s[i];
    d[i] = (val > 0.0) ? val : 0.0;
  }
}

static inline void apply_sigmoid(const matrix *src, matrix *dst) {
  const size_t total = (size_t)src->rows * src->cols;
  const double *restrict s = src->data;
  double *restrict d = dst->data;

#pragma omp parallel for schedule(static) if (total > 1024)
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

#pragma omp parallel for schedule(static) if (total > 1024)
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

#pragma omp parallel for schedule(static) if (total > 1024)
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

#pragma omp parallel if ((size_t)rows * cols > 256)
  {
    double *local_db = (double *)calloc(cols, sizeof(double));
    if (local_db != NULL) {
#pragma omp for schedule(static)
      for (uint32_t r = 0; r < rows; r++) {
        const size_t offset = (size_t)r * cols;
        for (uint32_t c = 0; c < cols; c++) {
          local_db[c] += p_dZ[offset + c];
        }
      }
#pragma omp critical
      {
        for (uint32_t c = 0; c < cols; c++) {
          p_db[c] += local_db[c];
        }
      }
      free(local_db);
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

#pragma omp parallel for reduction(+ : total_loss)                             \
    schedule(static) if (total > 1024)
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

#pragma omp parallel for reduction(+ : total_loss)                             \
    schedule(static) if (total > 1024)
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

#pragma omp parallel for reduction(+ : loss) schedule(static) if (total > 1024)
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

#pragma omp parallel for reduction(+ : loss) schedule(static) if (total > 1024)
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
  if (buffer_layers > 0) {
    for (size_t l = 0; l < buffer_layers; l++) {
      if (out != NULL && out[l] != NULL) {
        matrix_free(out[l]);
      }
      if (pre_activation != NULL && pre_activation[l] != NULL) {
        matrix_free(pre_activation[l]);
      }
      if (dWs != NULL && dWs[l] != NULL) {
        matrix_free(dWs[l]);
      }
      if (dbs != NULL && dbs[l] != NULL) {
        matrix_free(dbs[l]);
      }
      if (dZs != NULL && dZs[l] != NULL) {
        matrix_free(dZs[l]);
      }
      if (transposed_inputs != NULL && transposed_inputs[l] != NULL) {
        matrix_free(transposed_inputs[l]);
      }
      if (transposed_weights != NULL && transposed_weights[l] != NULL) {
        matrix_free(transposed_weights[l]);
      }

      if (m_Ws != NULL && m_Ws[l] != NULL) {
        matrix_free(m_Ws[l]);
      }
      if (v_Ws != NULL && v_Ws[l] != NULL) {
        matrix_free(v_Ws[l]);
      }
      if (m_bs != NULL && m_bs[l] != NULL) {
        matrix_free(m_bs[l]);
      }
      if (v_bs != NULL && v_bs[l] != NULL) {
        matrix_free(v_bs[l]);
      }
    }
  }

  if (deltas != NULL) {
    if (deltas[0] != NULL) {
      matrix_free(deltas[0]);
    }
    if (deltas[1] != NULL) {
      matrix_free(deltas[1]);
    }
    free(deltas);
    deltas = NULL;
  }

  if (loss_derivative_buf != NULL) {
    matrix_free(loss_derivative_buf);
    loss_derivative_buf = NULL;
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
  if (dZs != NULL) {
    free(dZs);
    dZs = NULL;
  }
  if (transposed_inputs != NULL) {
    free(transposed_inputs);
    transposed_inputs = NULL;
  }
  if (transposed_weights != NULL) {
    free(transposed_weights);
    transposed_weights = NULL;
  }

  if (m_Ws != NULL) {
    free(m_Ws);
    m_Ws = NULL;
  }
  if (v_Ws != NULL) {
    free(v_Ws);
    v_Ws = NULL;
  }
  if (m_bs != NULL) {
    free(m_bs);
    m_bs = NULL;
  }
  if (v_bs != NULL) {
    free(v_bs);
    v_bs = NULL;
  }

  buffer_layers = 0;
  buffer_batch_size = 0;
  adam_t = 0;
}

static bool allocate_buffers(size_t layer_count, uint32_t batch_size) {
  if (buffer_layers == layer_count && buffer_batch_size == batch_size &&
      out != NULL) {
    return true;
  }

  free_buffers();

  if (train_conf == NULL || train_conf->model == NULL ||
      train_conf->model->conf == NULL) {
    return false;
  }

  model_conf_t *conf = train_conf->model->conf;

  out = calloc(layer_count, sizeof(*out));
  pre_activation = calloc(layer_count, sizeof(*pre_activation));
  dWs = calloc(layer_count, sizeof(*dWs));
  dbs = calloc(layer_count, sizeof(*dbs));
  dZs = calloc(layer_count, sizeof(*dZs));
  transposed_inputs = calloc(layer_count, sizeof(*transposed_inputs));
  transposed_weights = calloc(layer_count, sizeof(*transposed_weights));

  m_Ws = calloc(layer_count, sizeof(*m_Ws));
  v_Ws = calloc(layer_count, sizeof(*v_Ws));
  m_bs = calloc(layer_count, sizeof(*m_bs));
  v_bs = calloc(layer_count, sizeof(*v_bs));

  if (!out || !pre_activation || !dWs || !dbs || !dZs || !transposed_inputs ||
      !transposed_weights || !m_Ws || !v_Ws || !m_bs || !v_bs) {
    free_buffers();
    return false;
  }

  uint32_t max_layer_dim = 0;
  for (size_t i = 0; i < conf->num_layers; i++) {
    if (conf->layers[i] > max_layer_dim) {
      max_layer_dim = conf->layers[i];
    }
  }

  deltas = calloc(2, sizeof(*deltas));
  if (!deltas) {
    free_buffers();
    return false;
  }

  deltas[0] = matrix_create(batch_size, max_layer_dim);
  deltas[1] = matrix_create(batch_size, max_layer_dim);
  loss_derivative_buf =
      matrix_create(batch_size, conf->layers[conf->num_layers - 1]);

  if (!deltas[0] || !deltas[1] || !loss_derivative_buf) {
    free_buffers();
    return false;
  }

  for (size_t l = 0; l < layer_count; l++) {
    uint32_t in_dim = conf->layers[l];
    uint32_t out_dim = conf->layers[l + 1];

    out[l] = matrix_create(batch_size, out_dim);
    pre_activation[l] = matrix_create(batch_size, out_dim);
    dWs[l] = matrix_create(in_dim, out_dim);
    dbs[l] = matrix_create(1, out_dim);
    dZs[l] = matrix_create(batch_size, out_dim);
    transposed_inputs[l] = matrix_create(in_dim, batch_size);
    transposed_weights[l] = matrix_create(out_dim, in_dim);

    m_Ws[l] = matrix_create(in_dim, out_dim);
    v_Ws[l] = matrix_create(in_dim, out_dim);
    m_bs[l] = matrix_create(1, out_dim);
    v_bs[l] = matrix_create(1, out_dim);

    if (!out[l] || !pre_activation[l] || !dWs[l] || !dbs[l] || !dZs[l] ||
        !transposed_inputs[l] || !transposed_weights[l] || !m_Ws[l] ||
        !v_Ws[l] || !m_bs[l] || !v_bs[l]) {
      free_buffers();
      return false;
    }
  }

  buffer_layers = layer_count;
  buffer_batch_size = batch_size;
  adam_t = 0;
  return true;
}

static bool allocate_memory(void) {
  if (train_conf == NULL || train_conf->model == NULL ||
      train_conf->X == NULL) {
    fprintf(
        stderr,
        "Error: No se estableció una configuración de entrenamiento válida.\n");
    return false;
  }

  model_t *model = train_conf->model;
  if (model->conf == NULL || model->conf->num_layers < 2) {
    fprintf(stderr, "Error: Configuración de modelo inválida para la "
                    "asignación de memoria.\n");
    return false;
  }

  size_t layer_count = model->conf->num_layers - 1;
  uint32_t batch_size = train_conf->X->rows;

  if (!allocate_buffers(layer_count, batch_size)) {
    fprintf(
        stderr,
        "Error: No se pudo asignar la memoria para los buffers del modelo.\n");
    return false;
  }

  if (model->weights == NULL || model->biases == NULL) {
    if (model->weights == NULL) {
      model->weights = calloc(layer_count, sizeof(matrix *));
    }
    if (model->biases == NULL) {
      model->biases = calloc(layer_count, sizeof(matrix *));
    }

    if (model->weights == NULL || model->biases == NULL) {
      fprintf(stderr,
              "Error: No se pudo asignar memoria para los parámetros.\n");
      return false;
    }

    for (size_t l = 0; l < layer_count; l++) {
      uint32_t in_dim = model->conf->layers[l];
      uint32_t out_dim = model->conf->layers[l + 1];

      if (model->weights[l] == NULL) {
        model->weights[l] = matrix_create(in_dim, out_dim);
        if (model->weights[l] == NULL) {
          fprintf(stderr,
                  "Error: No se pudo asignar memoria para la matriz de pesos "
                  "de la capa %zu.\n",
                  l);
          return false;
        }
        double limit = sqrt(6.0 / (double)in_dim);
        matrix_fill_random(model->weights[l], -limit, limit);
      }

      if (model->biases[l] == NULL) {
        model->biases[l] = matrix_create(1, out_dim);
        if (model->biases[l] == NULL) {
          fprintf(stderr,
                  "Error: No se pudo asignar memoria para la matriz de sesgos "
                  "de la capa %zu.\n",
                  l);
          return false;
        }
        matrix_fill(model->biases[l], 0.0);
      }
    }
  }

  return true;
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
    return NULL;
  }

  model_t *model = train_conf->model;
  size_t layer_count = model->conf->num_layers - 1;
  matrix *current_input = X;

  for (size_t l = 0; l < layer_count; l++) {
    matrix_mult(current_input, model->weights[l], pre_activation[l]);
    matrix_add_row_vector(pre_activation[l], model->biases[l]);

    if (model->conf->activations[l] == RELU) {
      apply_relu(pre_activation[l], out[l]);
    } else if (model->conf->activations[l] == SIGMOID) {
      apply_sigmoid(pre_activation[l], out[l]);
    } else {
      fprintf(stderr, "Error: Función de activación desconocida.\n");
      return NULL;
    }

    current_input = out[l];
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

static void model_backward(matrix *loss_deriv) {
  if (train_conf == NULL || train_conf->model == NULL) {
    return;
  }

  model_t *model = train_conf->model;
  size_t layer_count = model->conf->num_layers - 1;
  matrix *current_delta = loss_deriv;

  for (size_t l = layer_count; l-- > 0;) {
    matrix *W = model->weights[l];
    matrix *Z = pre_activation[l];
    matrix *dZ = dZs[l];

    if (model->conf->activations[l] == RELU) {
      compute_dZ_relu(current_delta, Z, dZ);
    } else {
      compute_dZ_sigmoid(current_delta, Z, dZ);
    }

    matrix *layer_input = (l == 0) ? train_conf->X : out[l - 1];
    matrix_transpose(layer_input, transposed_inputs[l]);
    matrix_mult(transposed_inputs[l], dZ, dWs[l]);

    compute_db(dZ, dbs[l]);

    if (l > 0) {
      matrix_transpose(W, transposed_weights[l]);
      matrix *next_delta = (current_delta == deltas[0]) ? deltas[1] : deltas[0];
      matrix_mult(dZ, transposed_weights[l], next_delta);
      current_delta = next_delta;
    }
  }
}

static inline void sgd_update_inplace(matrix *param, const matrix *grad,
                                      double lr) {
  const size_t total = (size_t)param->rows * param->cols;
  double *restrict p = param->data;
  const double *restrict g = grad->data;

#pragma omp parallel for schedule(static) if (total > 1024)
  for (size_t i = 0; i < total; i++) {
    p[i] -= lr * g[i];
  }
}

static inline void adam_update_inplace(matrix *param, const matrix *grad,
                                       matrix *m, matrix *v, double lr,
                                       double beta1, double beta2,
                                       double epsilon, uint32_t t) {
  const size_t total = (size_t)param->rows * param->cols;
  double *restrict p = param->data;
  const double *restrict g = grad->data;
  double *restrict pm = m->data;
  double *restrict pv = v->data;

  const double bias_correction1 = 1.0 - pow(beta1, (double)t);
  const double bias_correction2 = 1.0 - pow(beta2, (double)t);

#pragma omp parallel for schedule(static) if (total > 1024)
  for (size_t i = 0; i < total; i++) {
    double gi = g[i];

    pm[i] = beta1 * pm[i] + (1.0 - beta1) * gi;
    pv[i] = beta2 * pv[i] + (1.0 - beta2) * (gi * gi);

    double m_hat = pm[i] / bias_correction1;
    double v_hat = pv[i] / bias_correction2;

    p[i] -= lr * (m_hat / (sqrt(v_hat) + epsilon));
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

  model_t *model = train_conf->model;
  size_t layer_count = model->conf->num_layers - 1;
  double lr = train_conf->learning_rate;

  if (train_conf->optimizer == SGD) {
    for (size_t l = 0; l < layer_count; l++) {
      sgd_update_inplace(model->weights[l], dWs[l], lr);
      sgd_update_inplace(model->biases[l], dbs[l], lr);
    }
  } else if (train_conf->optimizer == ADAM) {
    adam_t++;

    const double beta1 = 0.9;
    const double beta2 = 0.999;
    const double epsilon = 1e-8;

    for (size_t l = 0; l < layer_count; l++) {
      adam_update_inplace(model->weights[l], dWs[l], m_Ws[l], v_Ws[l], lr,
                          beta1, beta2, epsilon, adam_t);
      adam_update_inplace(model->biases[l], dbs[l], m_bs[l], v_bs[l], lr, beta1,
                          beta2, epsilon, adam_t);
    }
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

  if (!allocate_memory()) {
    free_buffers();
    train_conf = NULL;
    return NULL;
  }

  uint32_t epochs = train_conf->epochs;
  uint32_t print_interval = (epochs >= 10) ? (epochs / 10) : 1;

  for (uint32_t epoch = 0; epoch < epochs; epoch++) {
    matrix *predictions = model_forward(train_conf->X);
    if (predictions == NULL) {
      fprintf(stderr, "Error: La predicción falló en la época %u.\n", epoch);
      free_buffers();
      train_conf = NULL;
      return NULL;
    }

    double loss = model_loss(train_conf->y, predictions, loss_derivative_buf);
    if (epoch % print_interval == 0 || epoch == epochs - 1) {
      printf("Epoch %u/%u - Loss: %.6f\n", epoch + 1, epochs, loss);
    }

    model_backward(loss_derivative_buf);
    model_optimize();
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
