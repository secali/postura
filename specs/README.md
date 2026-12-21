# Especificaciones (Spec-Driven Development)

Este repositorio sigue **Spec-Driven Development (SDD)**: cada cambio relevante de lógica ergonómica, métricas, umbrales o comportamiento de usuario se documenta primero como una especificación numerada antes de implementarse y verificarse.

## Flujo de trabajo

1. **Especificar**: crear o actualizar `specs/NNN-nombre.md` describiendo motivación, diseño geométrico/funcional, umbrales, prevención de falsos positivos y criterios de aceptación (`CA-N`).
2. **Probar**: añadir o ampliar pruebas en [`test_posture.py`](../test_posture.py) que verifiquen cada criterio de aceptación.
3. **Implementar**: modificar el código y la documentación hasta que toda la suite (`unittest`) pase sin regresiones.
4. **Registrar**: actualizar el estado de la especificación y dejar commits separados y trazables en Git.

## Índice de especificaciones

| ID | Título | Estado | Archivo |
| --- | --- | --- | --- |
| 001 | Sistema base de monitorización postural | Implementada | [001-sistema-postura-base.md](001-sistema-postura-base.md) |
| 002 | Detección de cuello extendido / mirando arriba | Implementada | [002-deteccion-extension-cervical.md](002-deteccion-extension-cervical.md) |
| 003 | Detección postural integral, flexión angular y evaluación combinada | Implementada | [003-deteccion-postural-integral.md](003-deteccion-postural-integral.md) |
