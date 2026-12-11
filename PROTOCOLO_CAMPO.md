# Protocolo de recolección y validación

**Objetivo:** evaluar la generalización de un modelo ViT de hojas de papa y medir el aporte de datos sintéticos. No confundir fotografías propias con públicas o sintéticas.

## Recolección
- Coordinar con productor y agrónomo; obtener autorización de captura y uso en investigación. Registrar fecha, localidad, finca/parcela, variedad, estado fenológico si se conoce, temperatura y condición ambiental. Evitar identificar personas en imágenes.
- Meta inicial orientativa: 200 imágenes reales por clase de hojas, 1,200 para seis clases. Buscar al menos 3 grupos independientes por clase para permitir particiones; preferiblemente más de 10 grupos y diferentes campañas/parcelas. El tamaño definitivo se determina por disponibilidad, variabilidad y precisión esperada. No fabricar síntomas ni provocar infecciones.
- Fotografiar vistas generales y detalle, con distintos ángulos e iluminación. Registrar todas las vistas bajo mismo grupo y planta. No mezclar vistas de planta completa con hojas recortadas sin controlar el tipo de imagen. No colocar imágenes de varios síntomas simultáneos en un clasificador de etiqueta única: marcar pendiente/excluir o definir un protocolo multietiqueta aparte.
- Para heladas, registrar evento, medición de temperatura o estación cercana, cronología y evaluación agronómica; descartar causas alternativas. Para marchitez bacteriana, diagnóstico especializado o laboratorio y referencia al informe de evidencia. No afirmar especie concreta si no está confirmada.
- Plagas: fotografía del insecto y estadio, revisión entomológica. Si solo se ve el daño, registrar `dano_insectos` (hojas) y no identificar especie. Confirmar con profesor los términos locales no resueltos antes de activar nuevas etiquetas.

## Registro CSV
Guardar archivos debajo de `datos/campo/<tarea>/<clase>/`. Cada fila debe tener `ruta` relativa a la raíz (ej. `datos/campo/hojas/sana/IMG001.jpg`), `tarea`, `clase`, `origen=campo`, `fuente` (colección propia), `grupo` (identificador global de parcela/campaña), `planta` (identificador global o único dentro de localidad), `fecha` (AAAA-MM-DD), `lugar`, `variedad`, `temperatura_c` (cuando corresponda), `severidad` (escala acordada o no evaluada), `metodo`, `evidencia` (código de informe/ficha de inspección), `revisor`, `estado` (pendiente, aprobado, rechazado), `licencia` (permiso de uso). No hay filas de ejemplo en el registro real para evitar contaminar el inventario. Para fuentes externas, usar el registro de públicos, documentar URL/DOI y permisos, sin declararlas propias.

## Evaluación de candidatos sintéticos
Revisar cada imagen con el especialista, sin usar el conjunto test para generar o seleccionar. Criterios: aspecto vegetal plausible, morfología coherente, lesiones congruentes con etiqueta, ausencia de artefactos que dominen la imagen, variación y ausencia de copias. Registrar aprobado/rechazado, revisor y razón. Revisar las duplicidades aproximadas también contra datos reales; el generador solo aplica control exacto automático. Una imagen sintética aprobada no acredita infección real ni diagnóstico.

## Evidencias para el profesor
Entregar manifiesto, conteos por procedencia, ficha de campo, informes diagnósticos (anonimizados si procede), criterios y resultados de revisión sintética, métricas por experimento y matriz de confusión. Mantener separados resultados históricos y nuevos. Reportar explícitamente las categorías sin datos suficientes y los experimentos no ejecutados.
