# -*- coding: utf-8 -*-
"""
Clasificación de Enfermedades en Hojas de Papa con Vision Transformer (ViT)
Adaptación desde CNN (TensorFlow/Keras) hacia ViT Fine-Tuning (Hugging Face + PyTorch)
Checkpoint: google/vit-base-patch16-224-in21k
"""

# ==============================================================================
# CELDA 1: INSTALAR LIBRERÍAS Y VERIFICAR GPU
# ==============================================================================
# En Google Colab ejecutar:
# !pip -q install kagglehub transformers datasets accelerate scikit-learn

import os
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

import kagglehub
import transformers
from transformers import (
    ViTImageProcessor,
    ViTForImageClassification,
    TrainingArguments,
    Trainer,
)

# Fijar semillas para reproducibilidad
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Versión de PyTorch:", torch.__version__)
print("Versión de Transformers:", transformers.__version__)
print("Dispositivo activo:", device)
if torch.cuda.is_available():
    print("GPU detectada:", torch.cuda.get_device_name(0))


# ==============================================================================
# CELDA 2: DESCARGAR DATOS AUTÉNTICOS DESDE KAGGLE
# ==============================================================================
ruta = Path(kagglehub.dataset_download("faysalmiah1721758/potato-dataset"))
print("Descargado:", ruta)


# ==============================================================================
# CELDA 3: BÚSQUEDA, CONTEO E INSPECCIÓN DE IMÁGENES POR CATEGORÍA
# ==============================================================================
archivos = sorted([
    archivo for archivo in ruta.rglob("*")
    if archivo.is_file()
    and archivo.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

print("Total de imágenes:", len(archivos))

cuentas = Counter(archivo.parent.name for archivo in archivos)
print("\nImágenes por categoría:")
for clase, cantidad in cuentas.items():
    print(clase, ":", cantidad)

print("\nEjemplos de imágenes:")
for archivo in archivos[:5]:
    print(archivo)


# ==============================================================================
# CELDA 4: MAPEO DE ETIQUETAS Y PARTICIÓN ESTRATIFICADA (70% / 15% / 15%)
# ==============================================================================
clases = [
    "Tizon temprano",
    "Tizon tardio",
    "Sana"
]

id2label = {i: nombre for i, nombre in enumerate(clases)}
label2id = {nombre: i for i, nombre in enumerate(clases)}

def detectar_clase(archivo):
    ruta_archivo = str(archivo).lower()
    if "early_blight" in ruta_archivo:
        return 0
    elif "late_blight" in ruta_archivo:
        return 1
    elif "healthy" in ruta_archivo:
        return 2
    return None

labels = np.array([detectar_clase(archivo) for archivo in archivos])

print("Cantidad de imágenes:", len(archivos))
print("Cantidad de etiquetas:", len(labels))
print("Categorías encontradas:", np.unique(labels))

indices = np.arange(len(archivos))
idx_train, idx_temp = train_test_split(
    indices, test_size=0.30,
    random_state=42, stratify=labels
)
idx_val, idx_test = train_test_split(
    idx_temp, test_size=0.50,
    random_state=42, stratify=labels[idx_temp]
)

print(f"\nPartición -> Entrenamiento: {len(idx_train)} | Validación: {len(idx_val)} | Prueba: {len(idx_test)}")


# ==============================================================================
# CELDA 5: PREPROCESAMIENTO (ViTImageProcessor), DATA AUGMENTATION Y PESOS
# ==============================================================================
MODEL_CHECKPOINT = "google/vit-base-patch16-224-in21k"
processor = ViTImageProcessor.from_pretrained(MODEL_CHECKPOINT)

IMG_SIZE = (processor.size["height"], processor.size["width"])  # (224, 224)
BATCH_SIZE = 32

# Data Augmentation solo para el conjunto de entrenamiento
train_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=18),
    transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

# Preprocesamiento estándar para validación y prueba
eval_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

class PotatoLeafViTDataset(Dataset):
    def __init__(self, rutas_imagenes, etiquetas, transform=None):
        self.rutas = rutas_imagenes
        self.etiquetas = etiquetas
        self.transform = transform

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, idx):
        imagen = Image.open(self.rutas[idx]).convert("RGB")
        if self.transform is not None:
            pixel_values = self.transform(imagen)
        else:
            pixel_values = processor(images=imagen, return_tensors="pt")["pixel_values"].squeeze(0)

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(self.etiquetas[idx], dtype=torch.long)
        }

rutas = np.array([str(a) for a in archivos])
etiquetas = labels.astype("int64")

train_ds = PotatoLeafViTDataset(rutas[idx_train], etiquetas[idx_train], transform=train_transforms)
val_ds   = PotatoLeafViTDataset(rutas[idx_val],   etiquetas[idx_val],   transform=eval_transforms)
test_ds  = PotatoLeafViTDataset(rutas[idx_test],  etiquetas[idx_test],  transform=eval_transforms)

# Cálculo de pesos balanceados para la función de pérdida
clases_unicas = np.unique(etiquetas[idx_train])
valores_pesos = compute_class_weight(
    class_weight="balanced",
    classes=clases_unicas,
    y=etiquetas[idx_train]
)

pesos = dict(zip(clases_unicas.tolist(), valores_pesos.tolist()))
pesos_tensor = torch.tensor(valores_pesos, dtype=torch.float32).to(device)

print("Datasets creados correctamente")
print("Entrenamiento:", len(train_ds))
print("Validación:", len(val_ds))
print("Prueba:", len(test_ds))
print("Pesos:", pesos)


# ==============================================================================
# CELDA 6: CARGAR MODELO ViTForImageClassification (FINE-TUNING COMPLETO)
# ==============================================================================
modelo = ViTForImageClassification.from_pretrained(
    MODEL_CHECKPOINT,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)
modelo.to(device)

total_params = sum(p.numel() for p in modelo.parameters())
trainable_params = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
print(f"Parámetros totales: {total_params:,} | Entrenables: {trainable_params:,}")


# ==============================================================================
# CELDA 7: ENTRENAMIENTO CON TRAINER PERSONALIZADO Y CROSS-ENTROPY PONDERADA
# ==============================================================================
def collate_fn(batch):
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch])
    }

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro")
    }

class WeightedViTTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(pixel_values=inputs.get("pixel_values"))
        logits = outputs.get("logits")

        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

pasos_por_epoca = (len(train_ds) + BATCH_SIZE - 1) // BATCH_SIZE
pasos_totales = pasos_por_epoca * 4
pasos_warmup = int(0.10 * pasos_totales)

training_args = TrainingArguments(
    output_dir="./vit_potato_checkpoints",
    num_train_epochs=4,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=pasos_warmup,
    lr_scheduler_type="linear",
    optim="adamw_torch",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    logging_steps=15,
    report_to="none",
    seed=42
)

trainer = WeightedViTTrainer(
    class_weights=pesos_tensor,
    model=modelo,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collate_fn,
    compute_metrics=compute_metrics
)

trainer.train()


# ==============================================================================
# CELDA 8: EVALUACIÓN FORMAL SOBRE EL CONJUNTO DE PRUEBA (TEST_DS)
# ==============================================================================
predicciones_test = trainer.predict(test_ds)
logits_test = predicciones_test.predictions
y_true = predicciones_test.label_ids
y_pred = np.argmax(logits_test, axis=-1)

test_acc = accuracy_score(y_true, y_pred)
test_f1_macro = f1_score(y_true, y_pred, average="macro")

print("=" * 60)
print("RESULTADOS EN EL CONJUNTO DE PRUEBA (TEST_DS)")
print("=" * 60)
print(f"Accuracy en Test:    {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"F1-Score Macro Test: {test_f1_macro:.4f}")
print("\nReporte de Clasificación:")
print(classification_report(y_true, y_pred, target_names=clases, digits=4))

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clases)
disp.plot(cmap="Greens", ax=ax, values_format="d")
plt.title("Matriz de Confusión - Vision Transformer (ViT)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# ==============================================================================
# CELDA 9: INFERENCIA INTERACTIVA CON SUBIDA DE ARCHIVO (GOOGLE COLAB)
# ==============================================================================
def inferencia_colab():
    from google.colab import files
    print("Sube una imagen de hoja de papa (.jpg, .jpeg, .png):")
    cargados = files.upload()
    nombre = next(iter(cargados))

    foto = Image.open(nombre).convert("RGB")
    entradas = processor(images=foto, return_tensors="pt")
    pixel_values = entradas["pixel_values"].to(device)
    print("Forma del tensor de entrada:", tuple(pixel_values.shape))  # (1, 3, 224, 224)

    modelo.eval()
    with torch.no_grad():
        outputs = modelo(pixel_values=pixel_values)
        probs = F.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

    clase_idx = int(np.argmax(probs))
    print("\n--- Probabilidades Predichas ---")
    for idx, nombre_clase in enumerate(clases):
        print(f"  [{idx}] {nombre_clase:<16}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
    print(f"\nDiagnóstico final: {clases[clase_idx]} ({probs[clase_idx]*100:.2f}%)")

