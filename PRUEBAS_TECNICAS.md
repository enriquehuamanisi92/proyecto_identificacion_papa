# Verificación técnica realizada

- Compilación Python de los cinco módulos: correcta.
- Prueba aislada con 60 imágenes aleatorias de prueba (30 por procedencia simulada), tres etiquetas ficticias y diez grupos por procedencia: correcta. Son datos de software, no fotos de plantas; no se distribuyen ni se consideran resultados científicos.
- Partición por grupo, cobertura de clases y separación real/sintética: correcta en la prueba.
- Bloqueo de clases faltantes y candidatos sintéticos no aprobados: correcto.
- CVAE: forward/backward, un ciclo de entrenamiento en CPU y generación de 42 candidatos de prueba; ejecución correcta. Los candidatos se eliminaron con el entorno temporal.
- Subconjuntos E4/E5/E6: 12/21/42 candidatos respectivamente en la prueba; selección anidada verificada.
- No se ejecutó entrenamiento ViT ni descarga de Kaggle/AgML o checkpoint en este entorno (sin dependencias Hugging Face ni acceso de descarga). El funcionamiento integral con datos agrícolas queda por verificar en Colab.
- No se incluyen métricas de prueba ficticias ni datos propios inventados.
