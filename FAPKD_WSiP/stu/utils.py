from __future__ import print_function, division
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWT1DForward

def split_coordinates_to_wavelets(coords, levels=2, wavelet='db1'):
    # Initialize the one-dimensional wavelet transform
    dwt = DWT1DForward(J=levels, wave=wavelet, mode='zero').to(coords.device)

    """将 (B, T, 2) 的坐标拆分为x和y, 分别进行1D小波变换"""
    x = coords[..., 0]  # (B, T)
    y = coords[..., 1]  # (B, T)
    
    # Transform x and y separately with input shape (B, C, T), where C = 1
    x_yl, x_yh = dwt(x.unsqueeze(1))
    y_yl, y_yh = dwt(y.unsqueeze(1))
    x_yl = x_yl.squeeze(1)
    y_yl = y_yl.squeeze(1)
    x_yh = [h.squeeze(1) for h in x_yh]
    y_yh = [h.squeeze(1) for h in y_yh]
    flat_x_yh = torch.cat(x_yh, dim=-1)
    flat_y_yh = torch.cat(y_yh, dim=-1)
    x_c = torch.cat((x_yl, flat_x_yh), dim=-1)
    y_c = torch.cat((y_yl, flat_y_yh), dim=-1)
    return x_c, y_c

def kl(s_wave, t_wave):
    s1 = s_wave[:,:7]
    s2 = s_wave[:,7:20]
    s3 = s_wave[:,20:]
    t1 = t_wave[:,:7]
    t2 = t_wave[:,7:20]
    t3 = t_wave[:,20:]
    loss1 = logit_distillation(s1, t1)
    loss2 = logit_distillation(s2, t2)
    loss3 = logit_distillation(s3, t3)
    loss = loss1 + loss2 + loss3
    return loss

def wavelet_kl_loss(student_coords, teacher_coords):
    # Convert to wavelet coefficients
    s_x, s_y = split_coordinates_to_wavelets(student_coords)
    t_x, t_y = split_coordinates_to_wavelets(teacher_coords)
    lossx = kl(s_x, t_x)
    lossy = kl(s_y, t_y)
    loss = lossx + lossy
    return loss

def logit_distillation(student_logits, teacher_logits, T=4):
    # Soften the logits
    p_teacher = F.softmax(teacher_logits / T, dim=1)
    p_student = F.softmax(student_logits / T, dim=1)
    # KL Divergence loss (scaled by T^2)
    loss_distill = F.kl_div(torch.log(p_student + 1e-8), p_teacher, reduction='batchmean') * (T ** 2)
    return loss_distill

def mse_cosine_distill(student_feat, teacher_feat, alpha=1.0, beta=1.0):
    """
    Distillation loss = alpha * MSE + beta * (1 - cosine similarity)
    Args:
        student_feat: Tensor of shape (B, T, D)
        teacher_feat: Tensor of shape (B, T, D)
        alpha: Weight of the mean squared error term
        beta: Weight of the cosine loss term
    Returns:
        loss: Scalar distillation loss
    """
    # Stop teacher gradient
    teacher_feat = teacher_feat.detach()
    # MSE Loss
    mse_loss = F.mse_loss(student_feat, teacher_feat)
    # Cosine Similarity Loss
    # Flatten (B, T, D) -> (B*T, D)
    B, T, D = student_feat.shape
    student_flat = student_feat.reshape(-1, D)
    teacher_flat = teacher_feat.reshape(-1, D)
    cosine_sim = F.cosine_similarity(student_flat, teacher_flat, dim=-1)  # (B*T,)
    cosine_loss = 1.0 - cosine_sim.mean()  # scalar
    # Combine
    total_loss = alpha * mse_loss + beta * cosine_loss
    return total_loss

def kl_feature_distill(student_feat, teacher_feat, T=1.0):
    """
    Apply softmax along the feature dimension, then compute the KL divergence.
    
    Args:
        student_feat: Tensor of shape (B, L, D)
        teacher_feat: Tensor of shape (B, L, D)
        T: Temperature, typically between 1 and 5
    """
    # Reshape to (B * L, D)
    B, L, D = student_feat.shape
    s = student_feat.reshape(-1, D)
    t = teacher_feat.reshape(-1, D)

    # Convert logits into probability distributions with softmax
    s_dist = F.log_softmax(s / T, dim=-1)        # log(Q)
    t_dist = F.softmax(t / T, dim=-1).detach()   # P

    # KL divergence: KL(P || Q)
    loss = F.kl_div(s_dist, t_dist, reduction='batchmean') * T * T
    return loss

def outputActivation(x):
    muX = x[:, :, 0:1]
    muY = x[:, :, 1:2]
    sigX = x[:, :, 2:3]
    sigY = x[:, :, 3:4]
    rho = x[:, :, 4:5]
    sigX = torch.exp(sigX)
    sigY = torch.exp(sigY)
    rho = torch.tanh(rho)
    out = torch.cat([muX, muY, sigX, sigY, rho], dim=2)
    return out

def CEloss(y_pred, y_gt):
    criterion = nn.CrossEntropyLoss()
    loss = criterion(y_pred, y_gt)
    return loss

def maskedMSE(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)
    muX = y_pred[:, :, 0]
    muY = y_pred[:, :, 1]
    x = y_gt[:, :, 0]
    y = y_gt[:, :, 1]
    out = torch.pow(x - muX, 2) + torch.pow(y - muY, 2)   
    acc[:, :, 0] = out
    acc[:, :, 1] = out
    acc = acc * mask
    lossVal = torch.sum(acc) / torch.sum(mask)
    return lossVal

# 1.8379 = torch.tensor(2*math.pi)
# sigX and sigY are inverse variances
def maskedNLL(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)
    muX = y_pred[:, :, 0]
    muY = y_pred[:, :, 1]
    sigX = y_pred[:, :, 2]
    sigY = y_pred[:, :, 3]
    rho = y_pred[:, :, 4]
    epsilon = 1e-6
    ohr = torch.pow(1 - torch.pow(rho, 2) + epsilon, -0.5)
    x = y_gt[:, :, 0]
    y = y_gt[:, :, 1]
    out = 1.8379 - torch.log(sigX * sigY * ohr) + 0.5 * torch.pow(ohr, 2) * (
        torch.pow(sigX, 2) * torch.pow(x - muX, 2) + torch.pow(sigY, 2) * torch.pow(y - muY,2) - 2 * rho * torch.pow(sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY))
    acc[:, :, 0] = out
    acc[:, :, 1] = out
    acc = acc * mask
    lossVal = torch.sum(acc) / (torch.sum(mask))
    return lossVal

def CELoss(pred, target):
    value = torch.log(torch.sum(pred * target, dim=-1))
    return -torch.sum(value) / value.shape[0]

def maskedMSETest(y_pred, y_gt, mask):
    acc = torch.zeros_like(mask)
    muX = y_pred[:, :, 0]
    muY = y_pred[:, :, 1]
    x = y_gt[:, :, 0]
    y = y_gt[:, :, 1]
    out = torch.pow(x - muX, 2) + torch.pow(y - muY, 2)
    acc[:, :, 0] = out
    acc[:, :, 1] = out
    acc = acc * mask
    lossVal = torch.sum(acc[:, :, 0], dim=1)
    counts = torch.sum(mask[:, :, 0], dim=1)
    loss = torch.sum(acc) / torch.sum(mask)
    return lossVal, counts, loss

def maskedNLLTest(args, fut_pred, lat_pred, lon_pred, fut, op_mask, num_lat_classes=3, num_lon_classes=2, use_maneuvers=True, avg_along_time=False):
    if use_maneuvers:
        acc = torch.zeros(op_mask.shape[0], op_mask.shape[1], num_lon_classes * num_lat_classes).to(args['device'])
        count = 0
        for k in range(num_lon_classes):
            for l in range(num_lat_classes):
                wts = lat_pred[:, l] * lon_pred[:, k]
                wts = wts.repeat(len(fut_pred[0]), 1)
                y_pred = fut_pred[k * num_lat_classes + l]
                y_gt = fut
                muX = y_pred[:, :, 0]
                muY = y_pred[:, :, 1]
                sigX = y_pred[:, :, 2]
                sigY = y_pred[:, :, 3]
                rho = y_pred[:, :, 4]
                ohr = torch.pow(1 - torch.pow(rho, 2), -0.5)
                x = y_gt[:, :, 0]
                y = y_gt[:, :, 1]
                out = -(0.5 * torch.pow(ohr, 2) * (torch.pow(sigX, 2) * torch.pow(x - muX, 2) + 0.5 * torch.pow(sigY, 2) * torch.pow(y - muY, 2) - rho * torch.pow(
                        sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY)) - torch.log(sigX * sigY * ohr) + 1.8379) 
                acc[:, :, count] = out + torch.log(wts)
                count += 1
        acc = -logsumexp(acc, dim=2)
        acc = acc * op_mask[:, :, 0]
        loss = torch.sum(acc) / torch.sum(op_mask[:, :, 0])
        if avg_along_time:
            lossVal = torch.sum(acc) / torch.sum(op_mask[:, :, 0])
            return lossVal
        else:
            lossVal = torch.sum(acc, dim=1)
            counts = torch.sum(op_mask[:, :, 0], dim=1)
            return lossVal, counts, loss
    else:
        acc = torch.zeros(op_mask.shape[0], op_mask.shape[1], 1).to(args['device'])
        y_pred = fut_pred
        y_gt = fut
        muX = y_pred[:, :, 0]
        muY = y_pred[:, :, 1]
        sigX = y_pred[:, :, 2]
        sigY = y_pred[:, :, 3]
        rho = y_pred[:, :, 4]
        ohr = torch.pow(1 - torch.pow(rho, 2), -0.5)
        x = y_gt[:, :, 0]
        y = y_gt[:, :, 1]
        out = 0.5 * torch.pow(ohr, 2) * (torch.pow(sigX, 2) * torch.pow(x - muX, 2) + torch.pow(sigY, 2) * torch.pow(y - muY, 2) - 2 * rho * torch.pow(
                sigX, 1) * torch.pow(sigY, 1) * (x - muX) * (y - muY)) - torch.log(sigX * sigY * ohr) + 1.8379
        acc[:, :, 0] = out
        acc = acc * op_mask[:, :, 0:1]
        loss = torch.sum(acc[:, :, 0]) / torch.sum(op_mask[:, :, 0])
        if avg_along_time:
            lossVal = torch.sum(acc[:, :, 0]) / torch.sum(op_mask[:, :, 0])
            return lossVal
        else:
            lossVal = torch.sum(acc[:, :, 0], dim=1)
            counts = torch.sum(op_mask[:, :, 0], dim=1)
            return lossVal, counts, loss
        
def logsumexp(inputs, dim=None, keepdim=False):
    if dim is None:
        inputs = inputs.view(-1)
        dim = 0
    s, _ = torch.max(inputs, dim=dim, keepdim=True)
    outputs = s + (inputs - s).exp().sum(dim=dim, keepdim=True).log()
    if not keepdim:
        outputs = outputs.squeeze(dim)
    return outputs