import timm
import torch.nn as nn

def get_convnext(num_classes= 102, pretrained= False):
    model = timm.create_model('convnext_tiny', pretrained=pretrained)
    model.head.fc = nn.Linear(model.head.in_features, num_classes)
    return model

def get_vit(num_classes= 102, pretrained= False):
    model = timm.create_model('vit_base_patch16_224', pretrained=pretrained)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model