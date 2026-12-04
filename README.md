# GeoSpatialVision

## Description

### An end-to-end geospatial computer vision framework for dataset generation, deep learning, prediction, and spatial reconstruction.An end-to-end geospatial computer vision framework for dataset generation, deep learning, prediction, and spatial post-processing.

GeospatialVision is a Python-based framework designed to streamline the development and application of deep learning models to large-scale georeferenced imagery. It provides an integrated workflow for transforming raster imagery and vector annotations into structured image datasets, training and evaluating classification models, generating predictions for previously unlabelled regions, and reconstructing spatially explicit outputs for geographic information systems (GIS).

The framework preserves geospatial information throughout the entire workflow, maintaining the relationship between source imagery, annotations, extracted image tiles, and model predictions.

Originally developed for tree species mapping from high-resolution UAV orthomosaics, GeospatialVision is designed around reusable methods that can be adapted to other geospatial image classification applications, including land-cover mapping and environmental monitoring.

![alt text](https://github.com/gvsam7/GeoSpatialVision/blob/main/Images/Wytham_TreeSpecies_Predicted_Map.PNG)

Images/Wytham_TreeSpecies_Predicted_Map.PNG

## Workflow

GeospatialVision consists of four interconnected stages:

### 1. Dataset Generation & Pre-processing

* Transforms georeferenced raster imagery and vector annotations into structured datasets suitable for deep learning.

* Partition large orthomosaics into fixed-size, non-overlapping image tiles.

* Align vector annotations with the coordinate reference system of the source imagery.

* Assign class labels based on spatial intersection and polygon coverage thresholds.

* Separate labelled and unlabelled tiles for supervised learning and subsequent inference.

* Generate GeoJSON metadata preserving tile coordinates, geographic boundaries, source imagery references, and annotation information.

* Support efficient processing of large raster datasets through block-wise reading and parallel image export.

### 2. Training & Evaluation

Uses the generated image tiles and associated labels to train and evaluate deep learning classification models.

* Load labelled image datasets for supervised training.

* Generate stratified training, validation, and testing subsets.

* Apply image transformations and data augmentation.

* Train convolutional neural network architectures.

* Evaluate model performance using accuracy, precision, recall, and F1-score.

* Save trained model checkpoints for subsequent inference.

### 3. Prediction & Geospatial Reconstruction

Applies trained models to previously unlabelled image tiles and reconstructs their spatial locations.

* Perform inference on unlabelled image tiles.

* Generate predicted class labels and associated confidence scores.

* Associate predictions with the original tile geometries using geospatial metadata.

* Export spatially explicit prediction datasets in GeoJSON format.

* Enable direct visualisation and analysis of prediction outputs in GIS software such as QGIS.

### 4. Rasterisation & Spatial Post-processing

Converts spatial prediction datasets into georeferenced raster outputs and applies spatial filtering to improve prediction consistency.

* Rasterise predicted class labels into georeferenced classification maps.

* Identify spatially isolated predictions using connected-component analysis.

* Apply class-specific minimum-area thresholds to identify potentially unreliable predictions.

* Reassign isolated predictions using neighbouring classes or flag them as unclassified.

* Generate alternative post-processed classification maps while preserving spatial referencing.

## Applications

GeospatialVision was developed to support reproducible geospatial deep learning workflows and can be adapted to applications such as:

* Tree species classification and forest canopy mapping.

* Land-cover and vegetation classification.

* Environmental and ecological monitoring.

* Classification of high-resolution aerial and satellite imagery.

* Other spatially referenced image classification tasks.

## Research and Dataset

GeospatialVision was originally developed as part of the research presented in:

**Cross-Validated Tree Species Map of a Mixed-Deciduous Woodland Generated Using UAV Imagery and Deep Learning.**

The accompanying dataset includes high-resolution UAV orthomosaics, manually annotated training data, and spatially explicit tree species classification maps for Wytham Woods, Oxfordshire, UK, acquired in 2024 and 2025.

## Dataset: [Zenodo DOI to be added]

## Publication: [Publication DOI to be added]

## Citation

If you use GeospatialVision in your research, please cite the associated publication and software release.

[Citation details to be added]

## License

[License information to be added]