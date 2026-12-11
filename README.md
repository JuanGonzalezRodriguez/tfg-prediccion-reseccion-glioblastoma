# Código del TFG: predicción de la resección completa (GTR) del glioblastoma a partir de RM preoperatoria

Este directorio reúne el código que produjo los resultados de la memoria. Parte de los DICOM de la colección UPenn-GBM, reconstruye la cohorte, preprocesa las imágenes, segmenta el tumor, calcula descriptores anatómicos y radiómicos, entrena los 34 modelos (tabulares, de imagen y de fusión) sobre la cohorte de 436 pacientes con un test de 86, valida los modelos en la cohorte externa del HUCA (7 pacientes) y genera las tablas, las figuras y la explicabilidad.

No incluye datos, imágenes, máscaras, pesos de modelos ni resultados.

## Estructura

```
config/          variables de entorno del pipeline (UPenn y HUCA)
preprocesado/    DICOM -> NIfTI, identificación de secuencias, cohorte, preprocesado nativo y paso a SRI24
segmentacion/    segmentación del tumor con nnU-Net (pesos BAMF, etiquetas BraTS)
anatomia/        FastSurfer-LIT, atlas en SRI24 y descriptores anatómicos; tabla del modelo de referencia
radiomica/       extracción con PyRadiomics y configuración congelada de binWidth
modelado/        partición, búsqueda BOHB y modelos (tabular, CNN/ViT y modelo fundacional)
fusion/          fusión FiLM de la imagen con las variables tabulares
huca/            validación externa: ingesta, fases 1-3 e inferencia de los 31 modelos
explicabilidad/  Grad-CAM, Integrated Gradients y SHAP
resultados/      informes, tablas y figuras de la memoria
```

## Qué hace cada bloque

**preprocesado/**
- `10_dcm2niix.sh`: convierte cada estudio DICOM a NIfTI con dcm2niix y guarda los metadatos de adquisición.
- `11_identify_sequences.py`: identifica T1, T1ce, T2 y FLAIR por los parámetros físicos (TR, TE, TI, dimensiones) y por el contraste, sin usar la descripción de la serie.
- `12_validate_sequences.py`: compara la identificación con las imágenes de referencia de la colección.
- `13_cohort_filter.py`: aplica los criterios de inclusión y deja la cohorte de 444 pacientes.
- `preproc.py` (lanzado con `run_preproc_full.sh`): en el espacio nativo, N4, corregistro rígido de T1ce, T2 y FLAIR a la T1 (en el HUCA, a la T1ce) y extracción de cerebro con HD-BET.
- `sri24_input.py` (usa `cls_input.py`): registro afín de la T1 a la plantilla SRI24 con ANTsPy. Genera la imagen en la plantilla completa (240×240×155) y el recorte de 160×192×160 a 1 mm, con la máscara de cerebro y la del tumor.
- `fundacional/`: convierte el recorte al formato del framework del modelo fundacional (`.b2nd`, z-score) y genera la máscara del tumor a la resolución del codificador.

**segmentacion/**
- `seg_native.py` (lanzado con `run_seg_444.sh --model nnunet`): aplica nnU-Net v2 con los pesos BAMF/BraTS sobre la rejilla de la T1 y comprueba el orden de los canales antes de cada inferencia. Las etiquetas siguen la convención BraTS (1 necrosis, 2 edema, 4 realce).

**anatomia/**
- `fastsurfer_lit_cohort.sh` y `lit_prepara_mascara.py`: FastSurfer-LIT (Docker) sobre la T1 con cráneo, con la lesión como máscara de inpainting.
- `anat_lib.py`: funciones comunes (atlas Harvard-Oxford y JHU en SRI24, lado del tumor, distancias y fracciones invadidas).
- `features_anat.py`: las 104 medidas anatómicas, con el atlas en SRI24 y con FastSurfer-LIT.
- `marcus5.py`: estructuras de la escala de Marcus. La importa el cálculo de descriptores del HUCA.
- `clinicas.py`: tabla del modelo de referencia (volumen del tumor y lado; la edad y el sexo se añaden al cargar los datos).

**radiomica/**
- `radiomica_sri24.py`: extracción con PyRadiomics sobre T1, T1ce, T2 y FLAIR en SRI24, para las regiones ET, TC y WT. Usa 27 tipos de imagen (original, 8 wavelet, 5 LoG, 4 transformaciones de intensidad, gradiente, 3 LBP 3D, 4 Gabor y un Fourier de la región) y un binWidth fijo por tipo de imagen.
- `config/radiomica_sri24_binwidths.json`: configuración de binWidth congelada antes de extraer.

**modelado/**
- `vuelco_cohorte_comun.py` y `vuelco_generar_interna.py`: cohorte común de 436 pacientes, test de 86 y partición interna de 3 para la búsqueda.
- `vuelco_bohb.py`: utilidades comunes de la búsqueda (partición, semilla, poda).
- `tabular/`: `bohb_tabular.py` entrena elastic net, XGBoost y TabPFN sobre el modelo de referencia, las anatómicas y la radiómica (con mRMR), con TPE sin poda. `vuelco_pipeline.py` guarda el preprocesado ajustado en el train para aplicarlo igual al test y al HUCA.
- `imagen/`: `bohb_img.py` busca los hiperparámetros de la CNN y el ViT con TPE + Hyperband (AdamW, coseno con calentamiento, label smoothing, aumento de datos, pesos de clase). `src/` contiene los modelos, el bucle de entrenamiento y la carga de datos.
- `fundacional/`: `bohb_fm.py` hace la misma búsqueda para el codificador ResEnc-L preentrenado (SSL3D), con ajuste parcial y pooling enmascarado en el tumor. Se ejecuta en el contenedor del framework, montando los ficheros de `models/`, `datasets/`, `framework/` y `cli_configs/`. `evaluation/make_oof.py` y `eval_heldout.py` generan las predicciones y la evaluación única en el test.

**fusion/**
- `vuelco_fusion_tabular.py`: genera el `.npz` con las variables tabulares crudas (bloque de referencia + anatómicas del atlas) estandarizadas con el train.
- `fusion.py` (CNN y ViT) y `resenc_fusion.py` + `gtr_fusion.py` + `_emb_tabular.py` (modelo fundacional): modulación FiLM de las características de imagen con las variables tabulares. En la ejecución, `fusion.py` va en `modelado/imagen/src/models/` y los otros tres junto a los ficheros del modelo fundacional.

**huca/**
- `huca_ingest.py`: ingesta de los DICOM del HUCA con la misma identificación de secuencias. El preprocesado se hace con `preproc.py` y `config/huca.env`.
- `huca_fase1.sh`: segmentación (`huca_seg.py`), paso a SRI24, control de calidad (`huca_qc.py`) y descriptores anatómicos (`huca_features_atlas.py`).
- `huca_fase2.sh`: radiómica (`huca_radiomica.py`) y tabla del modelo de referencia (`huca_clinicas.py`).
- `huca_fase3.py` y `huca_fase3_fm.sh`: inferencia de los 31 modelos sobre los 7 pacientes, con la salida como P(no-GTR).

**explicabilidad/**
- `interpretabilidad_cam.py`: Grad-CAM de la CNN y el ViT.
- `cam_fm.py` (con `run_cam_fm.sh`): Grad-CAM del modelo fundacional.
- `interpretabilidad_casos.py`: Integrated Gradients de la CNN T1ce.
- `interpretabilidad_fraccion.py`: fracción del mapa dentro del tumor.
- `interpretabilidad_shap.py`: KernelSHAP del mejor modelo tabular.

**resultados/**
- `informe_vuelco.py`: tabla de los 34 modelos en el test (AUROC, AUPRC) y Δ pareado por bootstrap frente al modelo de referencia.
- `informe_huca.py`: tablas de la validación externa y predicciones por paciente (anexo B).
- `material_resultados_datos.py`: datos de las tablas y figuras del capítulo de resultados y tabla de hiperparámetros (anexo A).
- `figuras_TFG_final.py` (con `figuras_TFGv3_C.py`, `figuras_TFGv3_DE.py` y el estilo `tfg_estilo.py`): figuras de resultados.
- `figuras_arquitecturas.py`, `figuras_atlas.py` y `make_fig_fastsurfer_606.py`: figuras de métodos.

## Ejecución

Las rutas se leen de `config/pipeline.env` (UPenn) y `config/huca.env` (HUCA). La variable `GTR_DATA` apunta a la carpeta de datos. Orden seguido:

1. Ingesta y cohorte: `10_dcm2niix.sh`, `11_identify_sequences.py`, `12_validate_sequences.py`, `13_cohort_filter.py`.
2. Preprocesado nativo: `bash preprocesado/run_preproc_full.sh`.
3. Segmentación: `bash segmentacion/run_seg_444.sh --model nnunet`.
4. Paso a SRI24: `python preprocesado/sri24_input.py --nproc 16` y `bash preprocesado/fundacional/run_cls_b2nd.sh`.
5. Anatomía: `bash anatomia/fastsurfer_lit_cohort.sh`; después `features_anat.py --mask-source nnunet_sri24 --anatomy-source atlas` y `--mask-source nnunet --anatomy-source fastsurfer_lit` (con `--cohort 444 --extended`), y `clinicas.py`.
6. Radiómica: `python radiomica/radiomica_sri24.py --nproc N`.
7. Partición: `vuelco_cohorte_comun.py --escribir` y `vuelco_generar_interna.py`.
8. Modelos: `bash modelado/tabular/vuelco_tabular.sh`, `bash modelado/imagen/vuelco_img.sh` y `bash modelado/fundacional/vuelco_fm.sh`.
9. Fusión: `python fusion/vuelco_fusion_tabular.py --anatomia atlas`. Después, los mismos lanzadores con las combinaciones de fusión (por ejemplo `vuelco_img.sh cnn:t1ce:fus` o `vuelco_fm.sh t1ce:fus`).
10. HUCA: ingesta y preprocesado con `config/huca.env`, y después `huca_fase1.sh`, `huca_fase2.sh`, `huca_fase3.py` y `huca_fase3_fm.sh`.
11. Explicabilidad: los scripts de `explicabilidad/`.
12. Resultados: `informe_vuelco.py`, `informe_huca.py`, `material_resultados_datos.py` y `figuras_TFG_final.py`.

Los scripts importan unos de otros con las rutas del repositorio original (`00_pipeline/`, `01_custom_models/`, `02_foundation_model/`, `features6/`, `modelado7/`, `modelado9/`, `seg_native/`). Para ejecutarlos hay que colocarlos en esa estructura; la tabla del final indica de dónde sale cada carpeta.

## Requisitos

| Herramienta | Versión |
|---|---|
| dcm2niix | 1.0.20220720 |
| ANTsPy (antspyx) | 0.6.3 |
| HD-BET | 2.0.1 |
| nnU-Net v2 | 2.8.1 (pesos BAMF, BraTS) |
| FastSurfer / FastSurfer-LIT | 2.5.4 (Docker `deepmi/fastsurfer`), neurolit 0.6.1 |
| PyRadiomics | 3.1.0 (Python 3.9; dependencias en `radiomica/config/requirements_radiomics.txt`) |
| PyTorch | 2.12.1 (segmentación, CNN y ViT), 2.13.0 (preprocesado), 2.14.1 (tabular); CUDA 13.0 |
| Optuna | 5.0.0 |
| scikit-learn | 1.9.0 / 1.9.1 |
| XGBoost | 3.4.1 |
| TabPFN | 9.1.0 |
| batchgenerators v2 / dynamic-network-architectures | 0.3.4 / 0.4.4 |
| Modelo fundacional | contenedor `nnssl-classification` (framework SSL3D), digest `sha256:8f231c95…` |
| Otros | nibabel, SimpleITK, numpy, pandas, matplotlib, shap |

Se usaron entornos separados para el preprocesado, la segmentación y los modelos de imagen, los modelos tabulares y la radiómica.

## Procedencia de los ficheros

| Carpeta | Origen en el repositorio |
|---|---|
| `config/` | `00_pipeline/config/` |
| `preprocesado/` | `00_pipeline/stages/` y `02_foundation_model/preprocessing/` |
| `segmentacion/` | `seg_native/` |
| `anatomia/` | `00_pipeline/tools/` y `features6/` |
| `radiomica/` | `00_pipeline/stages/` y `00_pipeline/config/` |
| `modelado/` | `00_pipeline/lib/` y `tools/`, `modelado9/`, `modelado7/`, `01_custom_models/` y `02_foundation_model/` |
| `fusion/` | `01_custom_models/src/models/`, `02_foundation_model/` y `modelado9/` |
| `huca/` | `00_pipeline/stages/` y `00_pipeline/tools/` |
| `explicabilidad/` | `modelado9/` y `02_foundation_model/evaluation/` |
| `resultados/` | `modelado9/` y `resultados/figuras_TFG_final/` |
