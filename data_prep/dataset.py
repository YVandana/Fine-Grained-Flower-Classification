import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(batch_size = 64, num_workers = 0):
    # Augmentations: Crop, Flip
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2, hue = 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean = [ 0.485, 0.456, 0.406 ],
                             std = [ 0.228, 0.225, 0.227])
    ])
    # Adding the RGB transform to avoid a PIL Image Error
    val_test_transform = transforms.Compose([
        transforms.Lambda(lambda img: img.convert('RGB') if hasattr(img, 'convert') else img),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean = [ 0.485, 0.456, 0.406 ],
                             std = [ 0.228, 0.225, 0.227])
    ])


    train_set = datasets.Flowers102(root= "./data", split= "train" , download= True, transform=train_transform)
    val_set = datasets.Flowers102(root= "./data", split= "val" , download= True, transform= val_test_transform)
    test_set = datasets.Flowers102(root= "./data", split= "test" , download= True, transform= val_test_transform)

    train_loader = DataLoader(train_set, batch_size = batch_size, shuffle = True, num_workers= 0, pin_memory= True)
    val_loader = DataLoader(val_set, batch_size = batch_size, shuffle = True, num_workers= 0, pin_memory= True)
    test_loader = DataLoader(test_set, batch_size = batch_size, shuffle = True, num_workers= 0, pin_memory= True)

    return train_loader, val_loader,test_loader