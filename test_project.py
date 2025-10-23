#!/usr/bin/env python3
"""
Быстрый тест функциональности проекта сравнения CNN архитектур
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms

def test_models_creation():
    """Тест создания всех моделей"""
    try:
        from models import get_model, count_parameters
        
        print("🧪 Тестируем создание моделей...")
        
        model_names = ['resnet18', 'vgg16', 'inception_v3', 'densenet161']
        
        for name in model_names:
            model = get_model(name, num_classes=26)
            total_params, _ = count_parameters(model)
            print(f"✅ {name}: {total_params:,} параметров")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при создании моделей: {e}")
        return False

def test_data_loading():
    """Тест загрузки EMNIST"""
    try:
        print("\\n🧪 Тестируем загрузку EMNIST...")
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # Попробуем загрузить небольшой кусок данных
        dataset = datasets.EMNIST(
            root='./data',
            split='letters', 
            train=True,
            download=True,
            transform=transform
        )
        
        print(f"✅ EMNIST загружен: {len(dataset)} образцов")
        print(f"✅ Количество классов: {len(dataset.classes)}")
        
        # Проверим один образец
        image, label = dataset[0]
        print(f"✅ Размер изображения: {image.shape}, метка: {label}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при загрузке данных: {e}")
        return False

def test_training_functions():
    """Тест функций обучения"""
    try:
        print("\\n🧪 Тестируем функции обучения...")
        
        from utils import train_epoch, validate
        from models import get_model
        from torch.utils.data import DataLoader
        
        # Создаем мини-датасет для теста
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        dataset = datasets.EMNIST(
            root='./data',
            split='letters',
            train=True,
            download=False,
            transform=transform
        )
        
        # Берем только первые 100 образцов
        subset = torch.utils.data.Subset(dataset, range(100))
        loader = DataLoader(subset, batch_size=16, shuffle=True)
        
        # Простая модель для теста
        model = get_model('resnet18', num_classes=26)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        device = torch.device('cpu')  # Используем CPU для теста
        
        # Тест одной эпохи
        train_loss, train_acc = train_epoch(model, loader, criterion, optimizer, device)
        print(f"✅ Функция train_epoch работает: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        
        # Тест валидации
        val_loss, val_acc = validate(model, loader, criterion, device)
        print(f"✅ Функция validate работает: Loss={val_loss:.4f}, Acc={val_acc:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании обучения: {e}")
        return False

def test_visualization():
    """Тест функций визуализации"""
    try:
        print("\\n🧪 Тестируем функции визуализации...")
        
        from utils import create_results_table
        import pandas as pd
        
        # Создаем тестовые данные
        test_histories = [
            {
                'train_loss': [0.5, 0.4, 0.3],
                'train_acc': [0.7, 0.8, 0.85],
                'val_loss': [0.6, 0.45, 0.35],
                'val_acc': [0.65, 0.75, 0.82]
            }
        ]
        
        test_names = ['TestModel']
        test_params = [1000000]
        
        df = create_results_table(test_histories, test_names, test_params)
        print(f"✅ Создание таблицы результатов работает")
        print(df)
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при тестировании визуализации: {e}")
        return False

def quick_training_test():
    """Быстрый тест обучения одной модели"""
    try:
        print("\\n🧪 Быстрый тест обучения модели...")
        
        from models import get_model
        from utils import train_model, get_emnist_data
        
        # Загружаем данные
        train_loader, test_loader, _ = get_emnist_data(batch_size=32)
        
        # Создаем небольшие подмножества для быстрого теста
        train_subset = torch.utils.data.Subset(train_loader.dataset, range(100))
        test_subset = torch.utils.data.Subset(test_loader.dataset, range(50))
        
        train_loader_small = DataLoader(train_subset, batch_size=16, shuffle=True)
        test_loader_small = DataLoader(test_subset, batch_size=16, shuffle=False)
        
        # Тестируем ResNet-18
        model = get_model('resnet18', num_classes=26)
        device = torch.device('cpu')
        
        history = train_model(
            model, train_loader_small, test_loader_small,
            'TestResNet', epochs=1, lr=0.01, device=device
        )
        
        print(f"✅ Тест обучения прошел успешно")
        print(f"   Train accuracy: {history['train_acc'][0]:.4f}")
        print(f"   Val accuracy: {history['val_acc'][0]:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при тесте обучения: {e}")
        return False

def main():
    """Запуск всех тестов"""
    print("🚀 Запуск тестов для проекта сравнения CNN архитектур")
    print("=" * 60)
    
    tests = [
        test_models_creation,
        test_data_loading,
        test_training_functions,
        test_visualization,
        quick_training_test
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\\n" + "=" * 60)
    print(f"🏁 Результат тестов: {passed}/{total} прошли успешно")
    
    if passed == total:
        print("🎉 Все тесты прошли! Проект готов к использованию.")
        print("\\n📝 Для запуска полного эксперимента:")
        print("   jupyter notebook cnn_architectures_comparison.ipynb")
    else:
        print("❌ Есть проблемы, проверьте ошибки выше")
        print("\\n🔧 Возможные решения:")
        print("   - Установите зависимости: pip install -r requirements.txt")
        print("   - Проверьте подключение к интернету для скачивания данных")
        print("   - Убедитесь что все файлы проекта на месте")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)