# Encoding y Clasificación de Hojas de Papa: Migración de CNN a Vision Transformer (ViT)

## 1. Resumen Arquitectónico: De CNN a Vision Transformer (BERT para Visión)

En esta carpeta se encuentra la refactorización completa del clasificador de enfermedades en hojas de papa (`faysalmiah1721758/potato-dataset`), migrando de una **Red Neuronal Convolucional (CNN)** entrenada desde cero en TensorFlow/Keras a un **Vision Transformer (`ViTForImageClassification`)** pre-entrenado (`google/vit-base-patch16-224-in21k`) mediante **Fine-Tuning completo** en PyTorch y Hugging Face.

| Componente | Implementación Original (CNN - Keras) | Refactorización Transformer (ViT - PyTorch/HF) |
| :--- | :--- | :--- |
| **Partición de Datos** | `train_test_split` estratificado (`70% / 15% / 15%`, `random_state=42`) | **Idéntica** (`1506` train, `323` val, `323` test) |
| **Mapeo de Clases** | `0: Tizon temprano`, `1: Tizon tardio`, `2: Sana` | **Idéntico** (`id2label` / `label2id`) |
| **Resolución y Escalado** | `128x128`, `Rescaling(1./255)` | `224x224`, `ViTImageProcessor` (`mean=[0.5,0.5,0.5]`, `std=[0.5,0.5,0.5]`) |
| **Tokenización Visual** | Filtros locales `Conv2D(3x3)` + `MaxPooling2D` | División en $14 \times 14 = 196$ parches de `16x16` píxeles + token `[CLS]` + *Positional Embeddings* |
| **Arquitectura Base** | 3 bloques `Conv2D` (~27.9K parámetros desde cero) | Encoder Transformer bidireccional de 12 capas (~85.8M parámetros pre-entrenados en ImageNet-21k) |
| **Desbalance de Clases** | `compute_class_weight("balanced")` en `model.fit(class_weight=pesos)` | `compute_class_weight("balanced")` integrado en `nn.CrossEntropyLoss(weight=pesos_tensor)` dentro de `WeightedViTTrainer` |
| **Optimizador y LR** | `Adam` por defecto, 8 épocas | `AdamW` (`lr=2e-5`, `weight_decay=0.01`, *warmup* lineal 10%), 4 épocas en GPU (`fp16`) |

## 2. Archivos en esta carpeta

- [`ViT_Clasificacion_Hojas_Papa.ipynb`](./ViT_Clasificacion_Hojas_Papa.ipynb): Notebook listo para abrir y ejecutar en **Google Colab con GPU (T4)**.
- [`vit_clasificacion_papa.py`](./vit_clasificacion_papa.py): Script completo en Python con todas las celdas documentadas en español.

