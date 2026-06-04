import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.manifold import TSNE
from tqdm import tqdm
from torch.cuda.amp import autocast
from torchvision import transforms
from PIL import Image

from data_prep.dataset import get_dataloaders
from training.models import get_convnext , get_vit


@torch.no_grad()

def get_features_and_preds(model, loader, device, model_type):
    
    # extracting features and predictions for Convnext and ViT
    model.eval()
    all_features = []
    all_preds = []
    all_labels = []

    # Hook to get features before classifer
    if model_type == 'convnext':
        feature_layer = model.head.norm
    elif model_type == 'vit':
        if hasattr(model, 'norm'):
            feature_layer = model.norm
        elif hasattr(model, 'head') and hasattr(model.head, 'norm'):
            feature_layer = model.head.norm
        else:
            print('Could not find norm layer, using model.head as hook point')
            feature_layer = model.head
    else:
        raise ValueError(f'Unkown model type; {model_type}. Use convnext or ViT')
           
    def hook_fn(module, input, output):
        all_features.append(output.cpu().numpy())

    #hook = model.head.norm.register_forward_hook(hook_fn)
    hook = feature_layer.register_forward_hook(hook_fn)

    for inputs, targets in tqdm(loader, desc='Extracting Features'):

        inputs = inputs.to(device)
        
        with autocast():
            outputs = model(inputs)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(targets.numpy())
        
    hook.remove()
    if len(all_features) == 0:
        raise RuntimeError('No features extracted. Check the hook placement')
    
    features = np.concatenate(all_features, axis= 0)

    return features, np.array(all_preds), np.array(all_labels)
def evaluate_model(model_type):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using Device: {device}')
    if model_type == 'convnext':
        model = get_convnext(num_classes= 102, pretrained= False).to(device)
        model_path = 'best_convnext.pth'
        _, _, test_loader = get_dataloaders(batch_size= 64)
    elif model_type == 'vit':
        model = get_vit(num_classes= 102, pretrained= False). to(device)
        model_path = 'best_vit.pth'
        _, _, test_loader = get_dataloaders(batch_size= 32)

    else :
        print(f'Error: {model_path} not found. Train Model First. Check Path')
        return

    model.load_state_dict(torch.load(model_path, map_location= device))
    model.eval()
    print(f'Loaded model from {model_path}')


    print(f'Extracting features and predictions')
    features, preds, labels = get_features_and_preds(model, test_loader, device, model_type)
    
    if model_type == 'vit' and features.ndim ==3:
        features = features[:, 0, :]
        print(f' ViT: Extracted CLS token. Features shape: {features.shape}')
    
    if features.ndim == 4:
        features = features.squeeze()
    

    print(f'Extracted Features Shape: {features.shape}')
    print(f'Number of predictions: {len(preds)}')

    # Classification Report
    print("\n" + "-"*60)
    print(f'Classification Report')
    print("-"*60)
    print(classification_report(labels, preds, digits= 3, zero_division= 0))
    report_dic = classification_report(labels, preds, digits= 3, zero_division= 0, output_dict= True)
    df = pd.DataFrame(report_dic).transpose()
    csv_path= f'visualisations/{model_type}/NotPretrained/classification_report_{model_type}.csv'
    df.to_csv(csv_path)
    print(f'Classification Report saved')

    # Confusion Matrix
    print("\n" + "-"*60)
    print(f'Normalized Confusion Report - ')
    print("-"*60)

    cm = confusion_matrix(labels, preds, normalize='true')
    plt.figure(figsize= (12, 10))
    sns.heatmap(cm, annot= False, cmap= 'Blues', cbar_kws={'label': 'Accuracy'})
    plt.title(f'Normalized Confusion Matrix - {model_type.upper()} - Oxford 102 Flowers', fontsize= 12)
    plt.xlabel('Predicted Class', fontsize= 12)
    plt.ylabel('True Class', fontsize= 12)
    plt.tight_layout()
    plt.savefig(f'visualisations/{model_type}/NotPretrained/confusion_matrix_{model_type}.png', dpi= 200)
    plt.close()
    print(f'Confusion matrix saved as confusion_matrix_{model_type}.png')

    # t-SNE (use a subset if test set is large - flower102 test is ~8000)

    print('Computing t-SNE...')

    n_samples = min(2000, len(features))
    indices = np.random.choice(len(features), n_samples, replace=False)
    features_subset = features[indices]
    labels_subset = labels[indices]


    tsne = TSNE(n_components= 2, perplexity= 30, random_state= 42, n_jobs= 1)
    embedded = tsne.fit_transform(features_subset)

    plt.figure(figsize= (12, 10))
    scatter = plt.scatter(
        embedded[:, 0], embedded[:, 1],
        c= labels_subset, cmap= 'tab20', alpha= 0.5, s= 10
        )
    
    plt.colorbar(scatter, label= 'Class')
    plt.title(f't-SNE of Test Features - {model_type} (n= {n_samples})', fontsize= 12)
    
    plt.xlabel('t-SNE Component 1', fontsize= 12)
    plt.ylabel('t-SNE Component 2', fontsize= 12)
    plt.savefig(f'visualisations/{model_type}/NotPretrained/tsne_{model_type}.png', dpi = 200)
    plt.close()
    print(f't-SNE plot saved as tsne_{model_type}.png')
    
    print(f'Evaluation Complete')

def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type= str, default= 'convnext', choices= ['convnext', 'vit'], help= 'Model to evaluate')
    args = parser.parse_args()

    print(f'Evaluating: {args.model.upper()}')
    evaluate_model(args.model)

    

if __name__ == '__main__':
    main()