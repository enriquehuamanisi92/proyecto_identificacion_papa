# ViT Papa ampliado | Levantamiento de observaciones

**Punto de partida:** el ZIP original se conserva íntegro en `original/`. Esta ejecución local sí produjo métricas nuevas: ViT P0 de hojas obtuvo 100% en el test público de 314 imágenes para tres semillas; el clasificador general AgML obtuvo accuracy 87.8% y F1 macro 87.0%. Son resultados de datos públicos, no validación de campo. El cuadernillo ejecutado documenta las métricas, curvas, matrices de confusión y límites.

## Descargar el repositorio completo desde GitHub
Este repositorio guarda las imágenes y los pesos grandes con Git LFS. Instala Git LFS antes de clonar; después ejecuta:

```powershell
git lfs install
git clone https://github.com/enriquehuamanisi92/proyecto_identificacion_papa.git
cd proyecto_identificacion_papa
git lfs pull
```

Sin Git LFS, GitHub entrega archivos de referencia en lugar de las imágenes y los pesos.

## 1. Ejecutar localmente en Windows / VS Code
1. Descomprimir el ZIP y abrir la carpeta `ViT_Papa_VSCode` en VS Code.
2. Instalar Python 3.11 o 3.12 y extensiones Microsoft Python y Jupyter.
3. Ejecutar `INSTALAR_WINDOWS.cmd` (o crear `.venv` e instalar `requirements.txt`). No es necesario activar PowerShell ni cambiar sus políticas de seguridad.
4. Abrir `ViT_Papa_VSCode.ipynb` y seleccionar `.venv\Scripts\python.exe` como kernel. Ejecutar celdas en orden.
5. Las dos descargas públicas están habilitadas: Kaggle se copia a `datos/publicos/kaggle/`, AgML a `datos/publicos/agml/`. Se muestran galerías y conteos antes de cualquier entrenamiento. Internet y espacio libre son necesarios.
6. El cuadernillo recalcula y muestra candidatos entre particiones; solo habilita entrenamiento cuando la lista está vacía y el hash del manifiesto se verifica. En esta ejecución corrió CVAE, P0 de hojas con tres semillas y el clasificador general AgML. Campo y plagas específicas requieren datos propios/verificados.
7. Si PyTorch no detecta CUDA, consultar https://pytorch.org/get-started/locally/ para instalar la distribución adecuada en `.venv`. CPU permite ejecutar descargas y galerías y entrenamiento (más lento). No se impone una versión CUDA sin conocer la GPU y controlador.

Comandos alternativos desde PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe descargar.py
```
Las dependencias se resuelven juntas en un entorno aislado; no se fijan fsspec/gcsfs de Colab. El ZIP de distribución local no trae los datasets descargados: se descargan a la primera ejecución. Esta versión no tiene fotografías propias. Los resultados de esta ejecución están en `resultados/` y embebidos en `ViT_Papa_VSCode.ipynb`; si mueve el proyecto, reconstruya el manifiesto porque contiene rutas absolutas.

## 2. Etiquetas y alcance

- **Hojas (base):** `tizon_temprano`, `tizon_tardio`, `sana` (se preserva el orden original de IDs).
- **Hojas (ampliado):** añade `helada`, `marchitez_bacteriana`, `dano_insectos`. La marcha bacteriana exige diagnóstico especializado o laboratorio con evidencia. Helada exige registro de temperatura y evidencia de evento. No se diagnostica el microorganismo por la imagen sola.
- **Plagas:** `gorgojo_andino_adulto`, `larva_gorgojo_andino`, `pulguilla`, `pulgon`, `larva_polilla_papa`. Son categorías propuestas, sujetas a confirmación entomológica. Se trabaja con imágenes recortadas donde se distingue el insecto o estadio; los daños sin insecto pertenecen a hojas. No se trata de detección de objetos ni de clasificación multietiqueta.
- **Agentes (complementario):** 7 categorías generales del dataset Shabrina et al. No equiparar `bacteria_general` a marchitez bacteriana ni `hongo_general` a tizón temprano. No se atribuye a especie por imagen. Se mantiene como tarea independiente.
- «Pulgo andino», «pulgo arequipeño» y «bacteria del niño»: pendientes de aclaración con el profesor/especialista. No se han asignado taxones ni creado etiquetas sin confirmar.

## 3. Datos propios y públicos
`datos/campo/registro.csv` es una plantilla sin fotos propias aprobadas; `datos/publicos/registro.csv` contiene los registros del conjunto AgML, incluidos los excluidos por la auditoría. Ver `PROTOCOLO_CAMPO.md`. El código ignora registros que no tengan `estado=aprobado` y exige evidencia, revisor y procedencia. Para imágenes de campo usar un identificador de grupo global (parcela/campaña, o finca completa cuando se busca generalización entre fincas); todas las fotografías correlacionadas deben pertenecer al mismo grupo, aunque haya distintas clases o tareas. No fotografiar una hoja repetidamente para inflar la muestra. La partición busca 70/15/15 por grupo, aproximada, no exacta. Se necesitan como mínimo 3 grupos independientes por clase y más grupos para una evaluación sólida. No cambiar la semilla de partición durante las comparaciones.

Se comprueban duplicados exactos mediante SHA-256 de píxeles decodificados, conservando campo antes de público; se rechazan etiquetas contradictorias. El hash perceptual dHash (distancia <=3) genera candidatos entre particiones para revisión manual; no garantiza eliminar duplicados recortados o tomados en secuencia. Debe revisarse también la procedencia, las plantas y las series de fotos. Para Kaggle y AgML no se dispone de grupos de plantas confirmados; se agrupan por archivo y se informa esta limitación. No afirmar validación por parcelas en esos datasets públicos.

## 4. Dataset complementario de campo (público, no propio)
```bash
python importar_agml.py
python datos.py preparar --descargar-kaggle
# revisar nuevamente candidatos
python datos.py aprobar-auditoria
python entrenar.py --tarea agentes --scope ampliado --experimento P0
```
Se descarga desde Hugging Face la versión AgML de `Potato Leaf Disease Dataset in Uncontrolled Environment` (3,076 imágenes, CC BY 4.0 según ficha). El importador conserva etiquetas generales en tarea aparte. Las cifras publicadas: Bacteria 569, Fungi 748, Healthy 201, Nematode 68, Pest 611, Phytopthora 347, Virus 532. Los conteos finales pueden variar por deduplicación. No hay aquí un conjunto verificado de heladas ni de especies locales de plagas. Para plagas específicas, incorporar imágenes aprobadas mediante registro (fuente pública o campo), consultar especialistas y verificar licencias. IP102 es una fuente exploratoria de insectos, no evidencia de especies andinas en papa.

## 5. Generación sintética y revisión
Se implementa un **CVAE convolucional condicional** de 128×128, latente de 64 dimensiones, pérdida L1 + 0.002 KL. Se entrena solamente con imágenes reales de la partición train, preserva las etiquetas y crea candidatos a partir de ruido latente; no es una transformación geométrica de una foto específica. La resolución de salida es menor que la de ViT; el procesador la adapta a 224×224. CVAE es una primera alternativa reproducible, no se afirma que genere lesiones fieles sin evaluación. Puede producir imágenes borrosas y artefactos. Si falla la revisión, investigar difusión/LoRA como alternativa posterior.
```bash
python sinteticos.py --tarea hojas --scope base --epochs 30 --ratio 1
```
Para alcance ampliado usar `--scope ampliado` cuando existan muestras de las nuevas clases. Cada candidato queda `pendiente`; revisar y editar `datos/sinteticos/hojas_base/revision.csv`: `estado=aprobado`, revisor y comentario. No se utilizan candidatos sin aprobación. El CSV se vincula al hash del manifiesto y a cada imagen. Los experimentos E4–E6 requieren cantidades aprobadas suficientes por clase; si se rechazan muchas, no se debe marcar a la fuerza. Archivar la generación anterior antes de repetir. Se permite generar candidatos adicionales con `--ratio 2` (hasta 5) para compensar rechazos; esto no modifica los porcentajes de entrenamiento E4–E6. La proporción 25/50/100% se calcula respecto al entrenamiento real combinado, por clase y redondeando hacia arriba. Las mismas muestras se anidan por semilla entre proporciones. La evaluación es exclusivamente real.

## 6. Experimentos comparables
| ID | Entrenamiento | Validación y prueba |
|---|---|---|
| P0 | Público | Público, interno (no comparar directamente con E1–E6) |
| E1 | Público | Campo reservado |
| E2 | Campo | Campo reservado |
| E3 | Público + campo | Campo reservado |
| E4 | E3 + 25% sintético | Campo reservado |
| E5 | E3 + 50% sintético | Campo reservado |
| E6 | E3 + 100% sintético | Campo reservado |

E1 ampliado se bloquea si no hay datos públicos de todas las categorías. En ese caso realizar E1–E6 en las tres clases originales y E2–E6 en las seis ampliadas, comparando únicamente dentro de cada alcance. Los cinco grupos de plagas son un estudio independiente. Usar las mismas particiones de campo para E1–E6, mismos hiperparámetros y semillas 42/43/44 para entrenamiento. El número de pasos varía con la cantidad de datos, lo que debe reportarse como limitación; un estudio de presupuesto fijo sería un control adicional. La selección de checkpoint se realiza con F1 macro de validación; la prueba no debe usarse para ajustar hiperparámetros. Reportar medias/desviación, tamaño de clase y matrices de confusión. Para inferencia estadística, usar bootstrap por parcela y no tratar fotografías correlacionadas como independientes.
```bash
python entrenar.py --tarea hojas --scope base --experimento E1 --seed 42
python entrenar.py --tarea hojas --scope ampliado --experimento E2 --seed 42
python entrenar.py --tarea hojas --scope ampliado --experimento E3 --seed 42
# Solo tras aprobar sintéticos:
python entrenar.py --tarea hojas --scope ampliado --experimento E4 --seed 42
python resumen.py
```
Cada ejecución guarda pesos, procesador, manifiestos de cada partición, historial, métricas, predicciones y matriz de confusión. Esta publicación incluye los pesos de los cuatro modelos P0 guardados en `resultados/`; los pesos de futuras ejecuciones se guardan localmente. El batch por defecto es 16 (reducir si falta memoria); el original usó 32. Se conserva checkpoint ViT-Base, ajuste completo, pérdida ponderada, AdamW, learning rate 2e-5 y 4 épocas. La nueva partición y preprocesamiento no son una réplica exacta del código histórico. No se han ejecutado entrenamientos ViT en esta entrega.

## 7. Fuentes
- Kaggle original: https://www.kaggle.com/datasets/faysalmiah1721758/potato-dataset
- Shabrina et al. (2024). A novel dataset of potato leaf disease in uncontrolled environment. Data in Brief 52, 109955. https://www.sciencedirect.com/science/article/pii/S2352340923009861
- Dataset DOI 10.17632/ptz377bwb8.1: https://data.mendeley.com/datasets/ptz377bwb8/1
- AgML: https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification
- IP102 (exploratorio): https://github.com/xpwu95/IP102
- Checkpoint: https://huggingface.co/google/vit-base-patch16-224-in21k

