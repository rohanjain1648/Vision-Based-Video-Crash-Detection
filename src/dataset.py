import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(data_dir, batch_size=32, input_size=224):
    """
    Creates DataLoaders for train and validation sets.
    
    Args:
        data_dir (str): Path to the data directory. Expected to have 'train' and 'val' subdirectories.
        batch_size (int): Batch size for the dataloaders.
        input_size (int): Input size for the model (DenseNet usually 224).
        
    Returns:
        dataloaders (dict): Dictionary containing 'train' and 'val' DataLoaders.
        dataset_sizes (dict): Dictionary containing size of 'train' and 'val' datasets.
        class_names (list): List of class names.
    """
    
    # Data Augmentation and Normalization
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((input_size, input_size)), # Resize first to ensure consistent size
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # ImageNet means/stds
        ]),
        'val': transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),
                                              data_transforms[x])
                      for x in ['train', 'val']}

    dataloaders = {x: DataLoader(image_datasets[x], batch_size=batch_size,
                                 shuffle=True, num_workers=4)
                   for x in ['train', 'val']}
                   
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    
    return dataloaders, dataset_sizes, class_names
