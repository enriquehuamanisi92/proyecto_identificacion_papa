# Resumen de Resultados: Clasificación de Enfermedades en Hojas de Papa con Vision Transformer (ViT)

## 1. Configuración Experimental y Entorno de Ejecución

- **Hardware utilizado:** GPU `NVIDIA GeForce RTX 2080 Super with Max-Q Design` (`CUDA`, precisión mixta `fp16=True`)
- **Framework:** `PyTorch 2.11.0+cu128` + `Hugging Face Transformers 5.20.2`
- **Modelo Base (Checkpoint):** `google/vit-base-patch16-224-in21k` (`85,800,963` parámetros entrenables, 100% Fine-Tuning completo)
- **Dataset:** `faysalmiah1721758/potato-dataset` (`2,152` imágenes RGB en total)
  - `0: Tizon temprano` (`Potato___Early_blight`): `1,000` imágenes
  - `1: Tizon tardio` (`Potato___Late_blight`): `1,000` imágenes
  - `2: Sana` (`Potato___healthy`): `152` imágenes (clase minoritaria fuerte: 7.06% del total)
- **Partición Estratificada (`random_state=42`):**
  - **Entrenamiento (70%):** `1,506` imágenes
  - **Validación (15%):** `323` imágenes
  - **Prueba / Test (15%):** `323` imágenes (`150` Tizón temprano, `150` Tizón tardío, `23` Sana)
- **Manejo de Desbalance (`compute_class_weight="balanced"` integrado en `nn.CrossEntropyLoss`):**
  - Peso Clase `0` (*Tizón temprano*): `0.7171`
  - Peso Clase `1` (*Tizón tardío*): `0.7171`
  - Peso Clase `2` (*Sana*): `4.7358` (penalización ~6.6x mayor para evitar que la clase minoritaria sea ignorada)

---

## 2. Evolución del Entrenamiento (Fine-Tuning durante 4 Épocas)

El entrenamiento utilizó el optimizador `AdamW` (`learning_rate=2e-5`, `weight_decay=0.01`, calentamiento lineal del 10% equivalente a `19` pasos de `192` pasos totales, `batch_size=32`).

| Época | Step | Train Loss (Fin de Época) | Val Loss | Val Accuracy | Val F1-Macro | Tiempo Eval (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 48 | `0.5387` | `0.3958` | `99.38%` (`0.9938`) | `0.9896` | `7.98 s` |
| **2** | 96 | `0.1601` | `0.1358` | **`100.00%`** (`1.0000`) | **`1.0000`** | `6.13 s` |
| **3** | 144 | `0.0939` | `0.0938` | **`100.00%`** (`1.0000`) | **`1.0000`** | `6.05 s` |
| **4** | 192 | `0.0804` | **`0.0855`** | **`100.00%`** (`1.0000`) | **`1.0000`** | `9.64 s` |

- **Tiempo total de entrenamiento (4 épocas):** `435.80 segundos` (~7.26 minutos, `13.82 muestras/s`).
- **Pérdida media global de entrenamiento (`train_loss`):** `0.2966`.

---

## 3. Evaluación Formal en el Conjunto de Prueba (`test_ds`)

Al evaluar sobre las **323 imágenes del conjunto de prueba (`test_ds`)** —datos completamente aislados durante el entrenamiento y la selección de hiperparámetros— el Vision Transformer alcanzó una clasificación perfecta:

- **Test Accuracy:** **`1.0000` (`100.00%`)**
- **Test F1-Score Macro:** **`1.0000`**

### Reporte de Clasificación por Categoría (`test_ds`)

| Categoría | Precision | Recall | F1-Score | Soporte (Imágenes) |
| :--- | :---: | :---: | :---: | :---: |
| **0: Tizón temprano** | `1.0000` | `1.0000` | `1.0000` | `150` |
| **1: Tizón tardío** | `1.0000` | `1.0000` | `1.0000` | `150` |
| **2: Sana (Minoritaria)** | `1.0000` | `1.0000` | `1.0000` | `23` |
| **Accuracy Global** | | | **`1.0000`** | **`323`** |
| **Macro Avg** | `1.0000` | `1.0000` | `1.0000` | `323` |
| **Weighted Avg** | `1.0000` | `1.0000` | `1.0000` | `323` |

### Matriz de Confusión (`test_ds`)

| Real \ Predicho | Tizón temprano (`0`) | Tizón tardío (`1`) | Sana (`2`) |
| :--- | :---: | :---: | :---: |
| **Tizón temprano (`0`)** | **150** | 0 | 0 |
| **Tizón tardío (`1`)** | 0 | **150** | 0 |
| **Sana (`2`)** | 0 | 0 | **23** |

*(Gráfico guardado en [`output_cell_8_fig_1.png`](./output_cell_8_fig_1.png) e incrustado directamente en la salida de la Celda 8 del notebook).*

---

## 4. Comparativa Directa: CNN Original (Keras) vs. Vision Transformer (ViT)

| Métrica / Característica | CNN Entrenada desde Cero (`Clase11_CNN_papa_V2.ipynb`) | Vision Transformer Fine-Tuning (`ViT_Clasificacion_Hojas_Papa.ipynb`) | Diferencia / Mejora |
| :--- | :---: | :---: | :---: |
| **Arquitectura** | 3 bloques `Conv2D` + `MaxPool2D` + `GAP` | `ViT-Base` (12 capas Transformer Encoder, parches `16x16`) | Atención global multi-cabeza estilo BERT |
| **Resolución de Entrada** | `128x128x3` | `224x224x3` (`196` tokens visuales + `[CLS]`) | Mayor definición espacial de lesiones foliares |
| **Parámetros Entrenables** | `27,939` | `85,800,963` (Pre-entrenados en ImageNet-21k) | Transferencia de representaciones visuales ricas |
| **Épocas de Entrenamiento** | `8` épocas | `4` épocas | **-50% épocas requeridas** |
| **Accuracy en Época 1 (Val)** | `45.51%` (`val_loss: 1.0415`) | **`99.38%`** (`val_loss: 0.3958`) | **+53.87 puntos porcentuales** desde la 1ª época |
| **Accuracy Final en Validación** | `75.23%` (máx. `77.09%` en época 6) | **`100.00%`** (`val_loss: 0.0855`) | **+24.77 puntos porcentuales** (reducción total del error) |
| **Accuracy / F1-Macro en Test** | No reportado en original (~75%) | **`100.00%` / `1.0000`** | Clasificación exacta incluso en la clase minoritaria (`Sana`) |

---

## 5. Prueba de Inferencia Individual (Celda 9)

- **Imagen evaluada:** `42148e3c-34d6-484e-a4b8-8dc037667a4c___RS_Early.B 8235.JPG`
- **Etiqueta real:** `Tizon temprano`
- **Tensor preprocesado por `ViTImageProcessor`:** `(1, 3, 224, 224)`
- **Distribución de probabilidades predicha (`Softmax`):**
  - `[0] Tizon temprano`: **`0.9331` (`93.31%`)**
  - `[1] Tizon tardio`: `0.0355` (`3.55%`)
  - `[2] Sana`: `0.0314` (`3.14%`)
- **Diagnóstico final:** `Tizon temprano` (**Correcto**, confianza de `93.31%`, visualización guardada en [`output_cell_9_fig_1.png`](./output_cell_9_fig_1.png)).

