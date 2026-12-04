"""
Author: Georgios Voulgaris
Date: 16/12/2025
Description: This script trains a supervised classifier on labelled crowns, evaluates performance,
             and applies the model to unlabelled imagery to produce a forest-wide species map
             with geospatial metadata for ecological analysis.
             It orchestrates the end-to-end workflow for tree crown classification:
              1. Argument parsing and experiment setup:
                - Reads command-line arguments (dataset, epochs, batch size, augmentation, etc.).
                - Configures device (GPU/CPU).
              2. Dataset preparation:
                - Loads crown image tiles via ImageFolder.
                - Removes the 'unlabelled' class and rebuilds indices.
                - Performs stratified train/validation/test splits on labelled data.
                - Wraps subsets with DataRetrieve to apply appropriate transforms and augmentations.
                - Constructs DataLoaders for training, validation, and testing.
              3. Model training:
                - Builds the classification model (ViT/CNN).
                - Runs the training loop for the specified number of epochs.
                - Logs training and validation accuracy.
                - Optionally saves checkpoints.
              4. Evaluation:
                - Computes precision, recall, and F1-score per class.
                - Exports results to CSV/Excel for reproducibility.
              5. Prediction on unlabelled tiles:
                - Loads unlabelled crowns via UnlabelledDataset.
                - Runs inference to generate predicted classes and confidence scores.
                - Joins predictions back to metadata.geojson by filename.
                - Exports georeferenced predictions as GeoJSON for QGIS visualisation.
                - Reports matched and missing georeferenced predictions.
"""

# Imports
import os
import torch
from torch import optim, nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
import numpy as np
import geopandas as gpd
from pandas import DataFrame
from sklearn.metrics import precision_recall_fscore_support as score
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset
from PIL import Image

from utilities.Save import save_checkpoint, load_checkpoint
from utilities.Data import DataRetrieve
from utilities.Config import train_transforms, val_transforms, test_transforms
from utilities.Networks import networks
from utilities.Hyperparameters import arguments

# Load Metadata
metadata = gpd.read_file("Wytham_Woods_Orthomosaic_2024_metadata.geojson")

# Create Output Folder
os.makedirs("Wytham_Woods_Orthomosaic_2024_Predictions", exist_ok=True)


def grad_norm(params):
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.detach().norm(2).item() ** 2
    return total ** 0.5


def step(data, targets, model, optimizer, criterion, train):
    with torch.set_grad_enabled(train):
        outputs = model(data)
        acc = outputs.argmax(dim=1).eq(targets).sum().item()
        loss = criterion(outputs, targets)

    if train:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return acc, loss


@torch.no_grad()
def get_all_preds(model, loader, device):
    all_preds = []
    for x, _ in loader:
        x = x.to(device)
        preds = model(x)
        all_preds.append(preds)
    return torch.cat(all_preds, dim=0).cpu()


@torch.no_grad()
def get_unlabelled_preds(model, loader, device):
    """For unlabelled datasets (returns predictions + paths)."""
    all_preds, all_paths = [], []
    for images, paths in loader:
        images = images.to(device)
        logits = model(images)
        preds = torch.softmax(logits, dim=1)   # convert logits → probabilities
        all_preds.append(preds.cpu())          # move to CPU before storing
        all_paths.extend(paths)
    return torch.cat(all_preds, dim=0), all_paths


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Custom Dataset class for unlabelled
class UnlabelledDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # Deterministic order
        self.image_paths = sorted(
            os.path.join(root_dir, fname)
            for fname in os.listdir(root_dir)
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            # Albumentations expects numpy array and returns dict
            augmented = self.transform(image=np.array(image))
            image = augmented["image"]

        # If the transform returns numpy array, convert to tensor
        if isinstance(image, np.ndarray):
            # Convert HWC (numpy) -> CHW (torch)
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            # If pixel range 0..255, scale to 0..1
            if image.max() > 1.0:
                image = image / 255.0

        return image, img_path


def main():
    args = arguments()

    # Device
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"Running on the {'GPU' if torch.cuda.is_available() else 'CPU'}")

    # Dataset selection
    if args.dataset == 'Wytham_Woods_Orthomosaic_2025':
        dataset_root = "Wytham_Woods_Orthomosaic_2025"
        dataset = ImageFolder(dataset_root)
    else:
        dataset_root = "Wytham_Woods_Orthomosaic_2024"
        dataset = ImageFolder(dataset_root)

    print(f"Dataset is {args.dataset}")

    # Manually remove 'unlabelled' and rebuild indices
    # if 'unlabelled' in dataset.classes:
    if 'unlabelled_test' in dataset.classes:  # for SingleOrtho
        orig_classes = dataset.classes.copy()

        # Remove 'unlabelled'
        # dataset.classes.remove('unlabelled')
        dataset.classes.remove('unlabelled_test')  # for SingleOrtho
        dataset.class_to_idx = {cls: idx for idx, cls in enumerate(dataset.classes)}

        # Rebuild samples and targets with new mapping
        new_samples = []
        new_targets = []
        for path, old_target in dataset.samples:
            cls_name = orig_classes[old_target]
            # if cls_name == 'unlabelled':
            if cls_name == 'unlabelled_test':  # for SingleOrtho
                continue
            new_target = dataset.class_to_idx[cls_name]
            new_samples.append((path, new_target))
            new_targets.append(new_target)

        dataset.samples = new_samples
        dataset.targets = new_targets

    print(f"Classes after removing 'unlabelled': {dataset.classes}")

    labels = dataset.classes
    num_classes = len(labels)
    y = dataset.targets
    dataset_len = len(dataset)

    print("Classes:", dataset.classes)
    print("num_classes:", len(dataset.classes))
    print("targets: min =", min(dataset.targets), "max =", max(dataset.targets))
    print("unique target count:", len(set(dataset.targets)))

    # Train/Val/Test split on labelled data
    idx_all = np.arange(dataset_len)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        idx_all, y, test_size=0.2, stratify=y, random_state=args.random_state, shuffle=True
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=args.random_state, shuffle=True
    )

    # Subsets
    train_ds = Subset(dataset, X_train)
    val_ds = Subset(dataset, X_val)
    test_ds = Subset(dataset, X_test)

    # Transformed datasets
    train_dataset = DataRetrieve(
        train_ds,
        transforms=train_transforms(args.width, args.height, args.Augmentation),
        augmentations=args.augmentation
    )
    val_dataset = DataRetrieve(
        val_ds,
        transforms=val_transforms(args.width, args.height)
    )
    test_dataset = DataRetrieve(
        test_ds,
        transforms=test_transforms(args.width, args.height)
    )

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    prediction_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Optional ViT config
    vit_cfg = dict(
        img_size=args.vit_img_size,
        patch_size=args.vit_patch_size,
        hidden_size=args.vit_hidden_size,
        num_layers=args.vit_layers,
        num_heads=args.vit_num_heads
    )

    # Network
    model = networks(
        architecture=args.architecture,
        in_channels=args.in_channels,
        num_classes=num_classes,
        pretrained=args.pretrained,
        requires_grad=args.requires_grad,
        global_pooling=args.global_pooling,
        version=args.version,
        vit_cfg=vit_cfg
    ).to(device)
    print(model)
    print(f"The model has {parameters(model):,} trainable parameters")

    # Loss and Optimiser
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Optional: load checkpoint
    if str(args.load_model).lower() == 'true':
        print(f"Load model is {args.load_model}")
        if device.type == "cpu":
            load_checkpoint(torch.load("my_checkpoint.pth.tar", map_location=torch.device('cpu')), model, optimizer)
        else:
            load_checkpoint(torch.load("my_checkpoint.pth.tar"), model, optimizer)

    # Train Network
    for epoch in range(args.epochs):
        model.train()
        train_correct = 0
        train_total = 0

        for data, targets in train_loader:
            data = data.to(device=device)
            targets = targets.to(device=device)

            if args.augmentation == "cutmix":
                pass
            else:
                num_correct, loss = step(
                    data, targets,
                    model=model,
                    optimizer=optimizer,
                    criterion=criterion,
                    train=True
                )
                train_correct += num_correct
                train_total += targets.size(0)

        train_avg_acc = train_correct / train_total

        # Saving model
        if args.save_model == 'True':
            if epoch % 10 == 0:
                checkpoint = {
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                save_checkpoint(checkpoint)

        # Evaluate Network
        model.eval()
        val_correct = 0
        val_total = 0

        for data, targets in val_loader:
            data = data.to(device=device)
            targets = targets.to(device=device)

            num_correct, val_loss = step(
                data, targets,
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                train=False
            )
            val_correct += num_correct
            val_total += targets.size(0)

        val_avg_acc = val_correct / val_total

        print(
            f"Epoch: {epoch + 1} \tTraining accuracy: {train_avg_acc * 100:.2f} "
            f"\n\t\tValidation accuracy: {val_avg_acc * 100:.2f}"
        )
        train_steps = len(train_loader) * (epoch + 1)

        # Periodic Checkpoint
        if (epoch + 1) % 10 == 0 and str(args.save_model).lower() == 'true':
            checkpoint = {'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch}
            save_checkpoint(checkpoint)

    # Evaluate on labelled test split
    model.eval()
    test_preds = get_all_preds(model, loader=prediction_loader, device=device)
    predictions = test_preds.argmax(dim=1)

    # Metrics on labelled test split
    precision, recall, f1_score_vals, support = score(y_test, predictions)
    test_acc = accuracy_score(y_test, predictions)
    print(f"Test Accuracy: {test_acc}")

    # Save class-wise metrics
    unique_labels = np.unique(y_test)
    class_names = [labels[i] for i in unique_labels]
    df = DataFrame({
        'class': class_names,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score_vals,
        'support': support
    })
    df.loc[len(df.index)] = ['Overall Accuracy', '', '', '', test_acc]
    df.to_excel('test.xlsx', sheet_name='sheet1', index=False)
    df.to_csv('test.csv', index=False)

    unlabelled_path = os.path.join(dataset_root, "unlabelled_test")
    if not os.path.isdir(unlabelled_path):
        print(f"Unlabelled path not found: {unlabelled_path}")
        return

    # Load unlabelled images using the custom dataset class
    unlabelled_dataset = UnlabelledDataset(root_dir=unlabelled_path,
                                                transform=test_transforms(args.width, args.height))
    unlabelled_loader = DataLoader(unlabelled_dataset, batch_size=args.batch_size, shuffle=False)

    # New (works for unlabelled dataset)
    probs_unlbl, paths_unlbl = get_unlabelled_preds(model, unlabelled_loader, device)
    pred_labels_unlbl = torch.argmax(probs_unlbl, dim=1)
    confidences_unlbl = probs_unlbl.max(dim=1).values

    # Metadata matching (by filename basename)
    if metadata is None or "filename" not in metadata.columns:
        raise ValueError("Metadata must be loaded and contain a 'filename' column for georeferencing.")
    # Build set of unlabelled filenames from predictions
    unlabelled_filenames = set(os.path.basename(p) for p in paths_unlbl)

    # Filter metadata to only include unlabelled crowns
    metadata_unlabelled = metadata[
        metadata["filename"].apply(lambda x: os.path.basename(str(x)) in unlabelled_filenames)
    ].copy()

    # Build index from filtered metadata
    metadata_index = {
        os.path.basename(str(row["filename"])): idx
        for idx, row in metadata_unlabelled.iterrows()
    }

    # Collect prediction rows
    predicted_rows = []
    matched, missing = 0, 0
    for idx, fname in enumerate(paths_unlbl):
        base = os.path.basename(fname)
        predicted_class = labels[pred_labels_unlbl[idx].item()]
        confidence = confidences_unlbl[idx].item()
        if base in metadata_index:
            geometry = metadata_unlabelled.loc[metadata_index[base], "geometry"]
            predicted_rows.append({
                "filename": base,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "geometry": geometry
            })
            matched += 1
        else:
            missing += 1

    # Diagnostics
    print(f"Predictions matched to metadata geometries: {matched}")
    print(f"Predictions with missing geometry: {missing}")

    # Export GeoDataFrame
    gdf = gpd.GeoDataFrame(predicted_rows, geometry="geometry", crs="EPSG:32630")
    out_path = "Wytham_Woods_2024.geojson"
    gdf.to_file(out_path, driver="GeoJSON")
    print(f"Saved georeferenced predictions to: {out_path}")


if __name__ == "__main__":
    main()