import albumentations as A
from albumentations.pytorch import ToTensorV2
import os
import numpy as np
import rasterio
from rasterio.transform import from_bounds
import json
from shapely.geometry import mapping


def export_prediction_geojson(
    predictions,
    confidences,
    metadata,
    class_names,
    output_path="predicted_metadata.geojson",
    crs=None,
    log_to_wandb=True,
):
    import os
    from collections import Counter

    features = []

    # Infer species from filename path if not already present
    if "species" not in metadata.columns:
        metadata["species"] = metadata["filename"].apply(
            lambda x: os.path.basename(os.path.dirname(x))
        )

    # Use training class-to-species mapping
    class_to_species = {i: species for i, species in enumerate(class_names)}

    # 🔍 Debug: Check alignment assumptions
    print(f"🔍 metadata rows: {len(metadata)}")
    print(f"🔍 predictions: {len(predictions)}")
    print(f"🔍 confidences: {len(confidences)}")

    if len(metadata) != len(predictions):
        print("Warning: metadata and predictions are not the same length. Assuming row-wise alignment.")
        metadata = metadata.iloc[:len(predictions)].copy()

    predicted_species_list = []

    for i in range(len(predictions)):
        pred_class = int(predictions[i].item())
        species_name = class_to_species.get(pred_class, "unknown")
        meta_row = metadata.iloc[i]
        confidence = round(confidences[i].item(), 4)

        # Debug: Print sample alignment
        if i < 5 or i == len(predictions) - 1:
            print(f"[{i}] filename: {meta_row['filename']} → predicted_class: {pred_class} → predicted_species: {species_name} → confidence: {confidence}")

        predicted_species_list.append(species_name)

        features.append({
            "type": "Feature",
            "properties": {
                "filename": meta_row["filename"],
                "predicted_class": pred_class,
                "predicted_species": species_name,
                "confidence": confidence
            },
            "geometry": mapping(meta_row.geometry)
        })

    # 🔍 Debug: Summary of predicted species
    species_counts = Counter(predicted_species_list)
    print("Predicted species distribution:")
    for species, count in species_counts.items():
        print(f"   {species}: {count}")

    # Determine CRS
    if crs is None:
        if hasattr(metadata, "crs") and metadata.crs is not None:
            crs = str(metadata.crs)
        else:
            crs = "EPSG:32630"  # fallback if not available

    geojson = {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {"name": crs}
        },
        "features": features
    }

    with open(output_path, "w") as f:
        json.dump(geojson, f)

    print(f"Vector prediction metadata saved to {output_path}")


def train_transforms(width, height, augmentation):
    if augmentation == "position":
        x = A.Compose(
            [
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
                A.Resize(width, height, p=1.),
                A.Rotate(limit=45, p=0.9),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                # A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),  # 30_10_2025
                ToTensorV2(),
                ]
            )
        print("Position Augmentation")
    elif augmentation == "cutout":
        x = A.Compose(
            [
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
                A.Resize(width, height, p=1.),
                A.Cutout(num_holes=1, max_h_size=12, max_w_size=12, fill_value=0, p=0.5),
                ToTensorV2(),
            ]
        )
        print("Cutout Augmentation")
    else:
        x = A.Compose(
            [
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
                A.Resize(width, height, p=1.),
                ToTensorV2(),
            ]
        )
        print("No Augmentation")
    return x


def val_transforms(width, height):
    return A.Compose(
        [
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
            A.Resize(width, height),
            ToTensorV2(),
        ]
    )


def test_transforms(width, height):
    return A.Compose(
        [
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255.0),
            A.Resize(width, height),
            ToTensorV2(),
        ]
    )