import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet18(num_classes=47):
    """ResNet-18 для EMNIST"""
    model = models.resnet18(pretrained=False)
    
    # Изменяем первый слой для grayscale изображений
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    
    # Изменяем последний слой для нужного количества классов
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

def get_vgg16(num_classes=47):
    """VGG-16 для EMNIST"""
    model = models.vgg16(pretrained=False)
    
    # Изменяем первый слой для grayscale
    model.features[0] = nn.Conv2d(1, 64, kernel_size=3, padding=1)
    
    # Изменяем классификатор
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    
    return model

def get_inception_v3(num_classes=47):
    """Inception v3 для EMNIST"""
    model = models.inception_v3(pretrained=False, aux_logits=False)
    
    # Изменяем первый слой для grayscale
    model.Conv2d_1a_3x3.conv = nn.Conv2d(1, 32, kernel_size=3, stride=2, bias=False)
    
    # Изменяем последний слой
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

def get_densenet161(num_classes=47):
    """DenseNet-161 для EMNIST"""
    model = models.densenet161(pretrained=False)
    
    # Изменяем первый слой для grayscale
    model.features.conv0 = nn.Conv2d(1, 96, kernel_size=7, stride=2, padding=3, bias=False)
    
    # Изменяем классификатор
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    
    return model

def get_model(model_name, num_classes=47):
    """Фабрика для создания моделей"""
    
    if model_name == 'resnet18':
        return get_resnet18(num_classes)
    elif model_name == 'vgg16':
        return get_vgg16(num_classes)
    elif model_name == 'inception_v3':
        return get_inception_v3(num_classes)
    elif model_name == 'densenet161':
        return get_densenet161(num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def count_parameters(model):
    """Подсчет параметров модели"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def get_model_info(model_name):
    """Информация о модели"""
    model = get_model(model_name)
    total_params, trainable_params = count_parameters(model)
    
    return {
        'name': model_name,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model': model
    }