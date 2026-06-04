import numpy as np
import torch
import torch.nn as nn

def mixup_data(x, y, alpha= 1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = (lam * x) + (1-lam)*(x[index, :])
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return (lam * criterion(pred, y_a)) + (1-lam)*(criterion(pred, y_b))

def cutmix_data(x, y, alpha= 1.0):
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(x.size(0)).to(x.device)
    y_a, y_b = y, y[rand_index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1- (((bbx2-bbx1)*(bby1-bby2))/ ((x.size()[-1])* x.size()[-2]))
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - (cut_w//2), 0, W)
    bby1 = np.clip(cy - (cut_h//2), 0, H)
    bbx2 = np.clip(cx + (cut_w//2), 0, W)
    bby2 = np.clip(cy + (cut_h//2), 0, H)
    return bbx1, bby1, bbx2, bby2

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing= 0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        log_prob = torch.log_softmax(pred, dim=-1)
        nll_loss = -log_prob.gather(dim=-1, index= target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        loss = ((1 - self.smoothing) * nll_loss) + (self.smoothing * smooth_loss)
        return loss.mean()