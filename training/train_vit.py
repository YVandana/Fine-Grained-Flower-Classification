import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import warnings
warnings.filterwarnings('ignore', category= FutureWarning, module= 'torch')

import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import pynvml


from data_prep.dataset import get_dataloaders
from models import get_vit
from train_utils import LabelSmoothingCrossEntropy, mixup_data, cutmix_data, mixup_criterion


# Initializing NVML to monitor GPU
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

def log_gpu_metrics(writer, step):
    """ Log GPU utilisation, memory, power to TensorBoard"""
    mem_alloc = torch.cuda.memory_allocated(0)/(1024**3)    # GiB
    mem_reserved = torch.cuda.memory_reserved(0)/(1024**3)  # GiB
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    power = pynvml.nvmlDeviceGetPowerUsage(handle)/1000.0   # Watts
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)

    writer.add_scalar('GPU/Memory_Allocated_GB', mem_alloc, step)
    writer.add_scalar('GPU/Memory_Reserved_GB', mem_reserved, step)
    writer.add_scalar('GPU/Utilisation_%', util.gpu, step)
    writer.add_scalar('GPU/Memory_Utilisation_%', util.memory, step)
    writer.add_scalar('GPU/Power_W', power, step)
    writer.add_scalar('GPU/Temperature_C', temp, step)
    # Log Peak Memory (reset)
    peak_mem = torch.cuda.max_memory_allocated(0) / (1024**3)
    writer.add_scalar('GPU/Peak_Memory_Allocated_GB', peak_mem, step)

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch, writer, global_step):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    pbar = tqdm(loader, desc= f'Epoch {epoch+1}')
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device, non_blocking= True), targets.to(device, non_blocking= True)
        

        # Randomly Applying MixUp and CutMix (50% chance)
        use_mixup = np.random.rand() < 0.5

        optimizer.zero_grad(set_to_none= True)


        if use_mixup:
            if np.random.rand() < 0.5:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, alpha= 0.2)
                with autocast():
                    outputs = model(inputs)
                    loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                inputs, targets_a, targets_b, lam = cutmix_data(inputs, targets, alpha= 0.2)
                with autocast():
                    outputs = model(inputs)
                    loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

        scaler.scale(loss).backward()


        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm= 1.0)


        scaler.step(optimizer)
        scaler.update()

        running_loss +=loss.item()
        # Approximate accuracy for progress bar (may be off for mixed targets)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        if not use_mixup:
            correct += predicted.eq(targets).sum().item()
        else:
            correct += predicted.eq(targets_a).sum().item()
        
        # Log every 10 batches
        if batch_idx % 10 == 0:
            step = global_step + batch_idx
            writer.add_scalar('Train/Loss_batch', loss.item(), step)
            log_gpu_metrics(writer, step)

        # Update Progress Bar
        pbar.set_postfix({'Loss': f'{loss.item():.3f}', 'Acc': f'{100.*correct/total:.2f}%' if total>0 else 'N/A'})

        global_step += len(loader)
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100. * correct / total if total > 0 else 0.0
        epoch_time = time.time() - start_time

        # Log epoch-level metrics
        writer.add_scalar('Train/Loss_epoch', epoch_loss, epoch+1)
        writer.add_scalar('Train/Accuracy_epoch', epoch_acc, epoch+1)
        writer.add_scalar('Train/Time_per_epoch_sec', epoch_time, epoch+1)

        # Images Per Second
        imgs_per_sec = len(loader.dataset) / epoch_time
        writer.add_scalar('Train/Images_per_sec', imgs_per_sec, epoch+1)

    return epoch_loss, epoch_acc, global_step

def validate(model, loader, criterion, device, epoch, writer):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc= 'Validating'):
            inputs, targets = inputs.to(device, non_blocking= True), targets.to(device, non_blocking= True)
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
    
    val_loss = running_loss / len(loader)
    val_acc = 100. * correct/ total
    writer.add_scalar('Val/Loss', val_loss, epoch+1)
    writer.add_scalar('Val/Accuracy', val_acc, epoch+1)

    return val_loss, val_acc

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using Device: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'Memory: {torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GB')
    
    # Hyperparameters
    batch_size = 32 # Batch size is smaller than Convnext (64) as ViT needs more memory
    epochs = 50 # Needs more epochs to to converge check with 50 aswell
    learning_rate = 1e-4 # 1e-4 for trained? Higher Learning Rate when training ViT from scratch
    weight_decay = 0.05
    
    print(f'Training Vision Transformer (ViT - Base/16) from scratch')
    print(f'Batch Size: {batch_size}, Epochs: {epochs}, LR: {learning_rate}')
    print('-'*60)


    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size, num_workers=0)

    model = get_vit(num_classes=102, pretrained= True).to(device)

    # Count Parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f'Total Parameters: {total_params:,}')
    print(f'Trainable Parameters: {trainable_params:,}')


    criterion = LabelSmoothingCrossEntropy(smoothing= 0.1)
    optimizer = AdamW(model.parameters(), lr= learning_rate, weight_decay= weight_decay)

    # Scheduler : warmup for 5 epochs, then cosine decay

    warmup_epochs = 10
    scheduler1 = LinearLR(optimizer,start_factor= 0.1, total_iters= warmup_epochs)
    scheduler2 = CosineAnnealingLR(optimizer, T_max= epochs - warmup_epochs)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler1, scheduler2], milestones= [warmup_epochs])

    scaler = GradScaler()
    writer = SummaryWriter('runs/vit_flowers_gpu')
    best_acc = 0.0
    global_step = 0

    for epoch in range(epochs):
        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, optimizer, criterion,scaler,
            device, epoch, writer, global_step
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch, writer)

        scheduler.step()

        # Log Learning Rate
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('LR', current_lr, epoch+1)

        print(f'Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.3f}, | Val Loss: {val_loss:.3f}, Acc: {train_acc:.2f} | LR: {current_lr:.2e}')
        
        # Save Best Model
        if(val_acc > best_acc):
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_vit.pth')
            print(f'    -> New Best Model Saved (acc: {best_acc:.2f}%)')
        
        if val_acc> 90:
            print(f'\n Reached 90% validation accuracy at epoch {epoch+1}!\n')
    
    writer.close()
    pynvml.nvmlShutdown()

    # Final Test Evaluation
    print('\n --- Test Evaluation ---')
    model.load_state_dict(torch.load('best_vit.pth'))
    test_loss, test_acc = validate(model, test_loader, criterion, device, epoch-1, writer)
    print(f'Test Loss: {test_loss:.3f}, Test Accuracy: {test_acc:.2f}%')

if __name__ == '__main__':
    main()