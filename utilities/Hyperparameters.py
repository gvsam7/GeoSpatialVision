import argparse


# Hyperparameters
def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=102)
    parser.add_argument("--in-channels", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=21)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--save-model", default=False)
    parser.add_argument("--load-model", default=False)
    parser.add_argument("--augmentation", default="cutout", help="cutout, cutmix")
    parser.add_argument("--Augmentation", default="none", help="none, position, cutout")
    parser.add_argument("--pretrained", default=True)
    parser.add_argument("--requires-grad", default=False)
    parser.add_argument("--global-pooling", default=None)
    parser.add_argument("--version", default="b0", help="b1:b7")
    parser.add_argument("--dataset", default="mixed", help="Wytham_Woods_Orthomosaic_2024, "
                                                           "Wytham_Woods_Orthomosaic_2025")
    parser.add_argument("--architecture", default="resnet18", help="resnet18=ResNet18, resnet50=ResNet50, "
                                                                   "resnet101=ResNet101, efficientnet=EfficientNet,"
                                                                   "densenet=DenseNet, "
                                                                   "tldensenet=TLDenseNet, vit=ViT, convnext=ConvNext,"
                                                                   "tlconvnext=TLConvNext")
    parser.add_argument("--vit_img_size", type=int, default=128)
    parser.add_argument("--vit_patch_size", type=int, default=16)
    parser.add_argument("--vit_hidden_size", type=int, default=128)
    parser.add_argument("--vit_layers", type=int, default=4)
    parser.add_argument("--vit_num_heads", type=int, default=8)

    return parser.parse_args()