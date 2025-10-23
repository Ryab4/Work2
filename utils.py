import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pandas as pd
import seaborn as sns

def get_emnist_data(batch_size=64):
    """Загрузка датасета EMNIST"""
    
    # Трансформации для EMNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Статистика MNIST/EMNIST
    ])
    
    # Загружаем EMNIST Letters (47 классов: A-Z, a-z, убирая дубликаты)
    train_dataset = datasets.EMNIST(
        root='./data',
        split='letters',
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.EMNIST(
        root='./data',
        split='letters',
        train=False,
        download=True,
        transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader, train_dataset.classes

def show_emnist_samples(train_loader, classes):
    """Показать примеры изображений из EMNIST"""
    
    # Получаем батч данных
    dataiter = iter(train_loader)
    images, labels = next(dataiter)
    
    # Создаем сетку изображений
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    axes = axes.ravel()
    
    for i in range(16):
        img = images[i].squeeze()
        label = labels[i].item()
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'Class: {label}')
        axes[i].axis('off')
    
    plt.suptitle('Примеры изображений из EMNIST Letters')
    plt.tight_layout()
    plt.show()

def analyze_class_distribution(train_loader):
    """Анализ распределения классов"""
    class_counts = {}
    
    print("Анализ распределения классов...")
    for _, labels in tqdm(train_loader):
        for label in labels:
            label = label.item()
            class_counts[label] = class_counts.get(label, 0) + 1
    
    # Визуализация распределения
    plt.figure(figsize=(15, 6))
    
    classes = sorted(class_counts.keys())
    counts = [class_counts[c] for c in classes]
    
    plt.bar(classes, counts)
    plt.title('Распределение классов в EMNIST Letters')
    plt.xlabel('Класс')
    plt.ylabel('Количество образцов')
    plt.xticks(rotation=90)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print(f"Общее количество классов: {len(classes)}")
    print(f"Минимальное количество образцов: {min(counts)}")
    print(f"Максимальное количество образцов: {max(counts)}")
    print(f"Среднее количество образцов: {np.mean(counts):.1f}")

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Обучение на одной эпохе"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    
    for data, target in pbar:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(output, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        # Обновляем progress bar
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def validate(model, test_loader, criterion, device):
    """Валидация модели"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Validation'):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    epoch_loss = running_loss / len(test_loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def train_model(model, train_loader, test_loader, model_name, epochs=5, lr=0.001, device='cpu'):
    """Полное обучение модели"""
    
    print(f"\\n{'='*50}")
    print(f"Обучение {model_name}")
    print(f"{'='*50}")
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # История обучения
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    for epoch in range(epochs):
        print(f"\\nЭпоха {epoch+1}/{epochs}")
        
        # Обучение
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Валидация
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        
        # Сохраняем историю
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    return history

def plot_training_history(histories, model_names):
    """Построение графиков обучения для всех моделей"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # График потерь на обучении
    axes[0, 0].set_title('Training Loss')
    for i, (history, name) in enumerate(zip(histories, model_names)):
        axes[0, 0].plot(history['train_loss'], label=name, marker='o')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # График потерь на валидации
    axes[0, 1].set_title('Validation Loss')
    for i, (history, name) in enumerate(zip(histories, model_names)):
        axes[0, 1].plot(history['val_loss'], label=name, marker='o')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # График точности на обучении
    axes[1, 0].set_title('Training Accuracy')
    for i, (history, name) in enumerate(zip(histories, model_names)):
        axes[1, 0].plot(history['train_acc'], label=name, marker='o')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # График точности на валидации
    axes[1, 1].set_title('Validation Accuracy')
    for i, (history, name) in enumerate(zip(histories, model_names)):
        axes[1, 1].plot(history['val_acc'], label=name, marker='o')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

def create_results_table(histories, model_names, model_params):
    """Создание таблицы результатов"""
    
    results = []
    
    for i, (history, name) in enumerate(zip(histories, model_names)):
        result = {
            'Модель': name,
            'Параметры (млн)': f"{model_params[i]/1e6:.1f}",
            'Лучшая Train Acc': f"{max(history['train_acc']):.4f}",
            'Лучшая Val Acc': f"{max(history['val_acc']):.4f}",
            'Финальная Train Loss': f"{history['train_loss'][-1]:.4f}",
            'Финальная Val Loss': f"{history['val_loss'][-1]:.4f}",
        }
        results.append(result)
    
    df = pd.DataFrame(results)
    return df

def plot_results_comparison(df):
    """Визуализация сравнения результатов"""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Сравнение точности
    val_acc = [float(acc) for acc in df['Лучшая Val Acc']]
    axes[0].bar(df['Модель'], val_acc, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    axes[0].set_title('Сравнение лучшей точности на валидации')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_xticklabels(df['Модель'], rotation=15)
    
    # Добавляем значения на столбцы
    for i, v in enumerate(val_acc):
        axes[0].text(i, v + 0.005, f'{v:.3f}', ha='center', va='bottom')
    
    # Сравнение количества параметров
    params = [float(p) for p in df['Параметры (млн)']]
    axes[1].bar(df['Модель'], params, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    axes[1].set_title('Количество параметров')
    axes[1].set_ylabel('Параметры (млн)')
    axes[1].set_xticklabels(df['Модель'], rotation=15)
    
    for i, v in enumerate(params):
        axes[1].text(i, v + 0.5, f'{v:.1f}M', ha='center', va='bottom')
    
    # Соотношение точность/параметры
    efficiency = [acc/param for acc, param in zip(val_acc, params)]
    axes[2].bar(df['Модель'], efficiency, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    axes[2].set_title('Эффективность (Точность/Параметры)')
    axes[2].set_ylabel('Accuracy per Million Parameters')
    axes[2].set_xticklabels(df['Модель'], rotation=15)
    
    for i, v in enumerate(efficiency):
        axes[2].text(i, v + 0.001, f'{v:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def print_final_summary(df):
    """Печать финального резюме"""
    
    print("\\n" + "="*80)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ СРАВНЕНИЯ АРХИТЕКТУР CNN")
    print("="*80)
    
    # Лучшая модель по точности
    best_acc_idx = df['Лучшая Val Acc'].astype(float).idxmax()
    best_model = df.iloc[best_acc_idx]['Модель']
    best_acc = df.iloc[best_acc_idx]['Лучшая Val Acc']
    
    print(f"🏆 Лучшая модель по точности: {best_model} ({best_acc})")
    
    # Самая эффективная модель
    val_acc = df['Лучшая Val Acc'].astype(float)
    params = df['Параметры (млн)'].astype(float)
    efficiency = val_acc / params
    most_efficient_idx = efficiency.idxmax()
    efficient_model = df.iloc[most_efficient_idx]['Модель']
    
    print(f"⚡ Самая эффективная модель: {efficient_model}")
    
    # Самая быстрая в обучении (меньше параметров)
    fastest_idx = params.idxmin()
    fastest_model = df.iloc[fastest_idx]['Модель']
    
    print(f"🚀 Самая быстрая модель: {fastest_model}")
    
    print("="*80)