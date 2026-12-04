import torchvision
from torch import nn
import torch
import torch.nn.functional as F
import timm
from models.ResNet import ResNet18, ResNet50, ResNet101, ResNet152
from models.EfficientNet import EfficientNet


def networks(architecture, in_channels, num_classes, pretrained, requires_grad, version, vit_cfg=None):
    if architecture == 'resnet18':
        model = ResNet18(in_channels, num_classes)
    elif architecture == 'resnet50':
        model = ResNet50(in_channels, num_classes)
    elif architecture == 'resnet101':
        model = ResNet101(in_channels, num_classes)
    elif architecture == 'efficientnet':
        print(f"version: {version}")
        model = EfficientNet(version, in_channels, num_classes)
    elif architecture == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=False)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif architecture == 'resnet101_pytorch':
        model = torchvision.models.resnet101(pretrained=False)
        # Replace final FC layer
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        # Ensure all parameters are trainable (default)
        for p in model.parameters():
            p.requires_grad = True
    elif architecture == 'densenet':
        model = torchvision.models.densenet161(pretrained=False)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        for p in model.parameters():
            p.requires_grad = True  # default, ensures all layers train
    elif architecture == 'tldensenet':
        if pretrained:
            print(f"Transfer Learning enabled (pretrained={pretrained})")

        try:
            # Newer torchvision API (>= 0.13)
            from torchvision.models import DenseNet161_Weights
            weights = DenseNet161_Weights.IMAGENET1K_V1 if pretrained else None
            model = torchvision.models.densenet161(weights=weights)
        except Exception:
            # Older API
            model = torchvision.models.densenet161(pretrained=pretrained)

            # Replace classifier for your task
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)

        # Freeze or unfreeze the backbone
        for p in model.parameters():
            p.requires_grad = requires_grad

        # Ensure classifier always trains
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif architecture == 'vit_small_16':
        # model = torchvision.models.vit_s_16(weights=None)
        model = timm.create_model('vit_small_patch16_224', pretrained=False, img_size=128)
        # Replace classifier head
        # model.heads = nn.Linear(model.heads.in_features, num_classes)
        model.head = nn.Linear(model.head.in_features, num_classes)  # for timm
    elif architecture == 'convnext':
        # Train from scratch
        model = torchvision.models.convnext_tiny(weights=None)  # no pretrained weights

        # Replace classifier head
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

        # Ensure all layers are trainable
        for p in model.parameters():
            p.requires_grad = True
    elif architecture == 'tlconvnext':
        # small, safe ConvNeXt variant — uses torchvision pretrained weights when requested
        try:
            # torchvision >= 0.13 style
            from torchvision.models import ConvNeXt_Tiny_Weights
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            model = torchvision.models.convnext_tiny(weights=weights)
        except Exception:
            # older torchvision accepts pretrained=True/False
            model = torchvision.models.convnext_tiny(pretrained=pretrained)

        # replace classifier head to match num_classes
        # convnext.classifier is a Sequential ending with Linear; take last module
        try:
            in_features = model.classifier[-1].in_features
        except Exception:
            # fallback: some torchvision versions expose model.classifier.in_features directly
            in_features = model.classifier.in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

        # freeze / unfreeze according to requires_grad (but keep classifier trainable)
        for p in model.parameters():
            p.requires_grad = requires_grad
        for p in model.classifier.parameters():
            p.requires_grad = True
    else:
        model = ResNet152(in_channels, num_classes)
    return model