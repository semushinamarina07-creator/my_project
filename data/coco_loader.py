import torch
from torch.utils.data import DataLoader
from .transforms import get_transform
from evaluation.coco_evaluator import CocoDetection  # Импорт из вашего кода COCO

def create_coco_datasets(coco_annotation_path, image_folder, train_transform, val_transform):
    """Создание train и val датасетов"""
    # Train dataset
    train_dataset = CocoDetection(
        img_folder=image_folder,
        ann_file=coco_annotation_path,
        transforms=train_transform
    )
    
    # Val dataset (без аугментаций)
    val_dataset = CocoDetection(
        img_folder=image_folder,
        ann_file=coco_annotation_path,
        transforms=val_transform
    )
    
    return train_dataset, val_dataset

def create_data_loaders(batch_size=4):
    """Создание DataLoader для обучения"""
    image_folder = '/content/drive/MyDrive/НИР/data/JPEGImages'
    coco_annotation_path = '/content/drive/MyDrive/НИР/coco_annotations_train.json'
    
    train_transform = get_transform(train=True)
    val_transform = get_transform(train=False)
    
    train_dataset, val_dataset = create_coco_datasets(
        coco_annotation_path, image_folder, train_transform, val_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: tuple(zip(*x)),
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda x: tuple(zip(*x)),
        num_workers=2
    )
    
    return train_loader, val_loader
