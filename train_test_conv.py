import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
from utils import mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs

def train_test_conv_vae(model, train_loader, val_loader, num_epochs = 3):
    """
    Trains and tests ALIGNN VAE.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    device = torch.device("cuda")
    model.to(device)

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    coords_criterion = nn.MSELoss(reduction = 'mean')
    # node_class_criterion = nn.BCELoss()
    params = model.parameters()
    model_total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=1e-5)
    print(f"Number of parameters: {model_total_params}")

    ######## OPTIMIZATION LOOP ########
    save_dir = '/home/jupyter/zeo_topology/results/96T/conv_vae/'
    if os.path.exists(save_dir) == False:
        os.makedirs(save_dir)
    results_dict = {
        'Frac Coords Loss': {'Train': [], 'Test': []},
        'Frac Coords MAE': {'Train': [], 'Test': []},
        'Frac Coords MAE Zeros': {'Train': [], 'Test': []},
        'Frac Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Frac Coords % MAE Non-Zeros': {'Train': [], 'Test': []}
    }

    t0 = time.time()
    for epoch in range(num_epochs):
        t = time.time()
        train_init_time = time.time()

        # train
        all_losses_train, all_results_train, targets_train, preds_train = train_loop_conv_vae(train_loader, model, coords_criterion, optimizer, epoch, device)
        coords_losses_train = all_losses_train
        coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train = all_results_train
        
        # test
        all_losses_test, all_results_test, targets_test, preds_test = test_loop_conv_vae(val_loader, model, coords_criterion, optimizer, epoch, device)
        coords_losses_test = all_losses_test
        coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test = all_results_test

        # # store train and test results
        results_dict['Frac Coords Loss']['Train'].append(coords_losses_train)
        results_dict['Frac Coords Loss']['Test'].append(coords_losses_test)
        results_dict['Frac Coords MAE']['Train'].append(coords_mae_train)
        results_dict['Frac Coords MAE']['Test'].append(coords_mae_test)
        results_dict['Frac Coords MAE Zeros']['Train'].append(coords_zeros_mae_train)
        results_dict['Frac Coords MAE Zeros']['Test'].append(coords_zeros_mae_test)
        results_dict['Frac Coords MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_train)
        results_dict['Frac Coords MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_test)
        results_dict['Frac Coords % MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_perc_train)
        results_dict['Frac Coords % MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_perc_test)

        print('#########EPOCH TIME: {}#########'.format(time.time()-t))

        if ((epoch == 0) or (epoch == (num_epochs-1))):
            torch.save(targets_train, os.path.join(save_dir, "targets_train_epoch_{}.pt".format(epoch)))
            torch.save(preds_train, os.path.join(save_dir, "preds_train_epoch_{}.pt".format(epoch)))
            torch.save(targets_test, os.path.join(save_dir, "targets_test_epoch_{}.pt".format(epoch)))
            torch.save(preds_test, os.path.join(save_dir, "preds_test_epoch_{}.pt".format(epoch)))

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plot_and_save_results_graphs(save_dir, results_dict)

def train_loop_conv_vae(loader, model, coords_criterion, optimizer, epoch, device):
    coords_losses = []
    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (coords_matx, zeo_code) in enumerate(loader):
        coords_matx = coords_matx.to(device)
        optimizer.zero_grad()

        coords_matx_pred = model(coords_matx)
        coords_loss = coords_criterion(coords_matx_pred, coords_matx)

        (coords_mae, coords_mae_perc, 
        coords_zeros_mae, coords_mae_perc_zeros, 
        coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_matx_pred, coords_matx)

        coords_losses.append(coords_loss.item())
        coords_maes.append(coords_mae)
        coords_mae_percs.append(coords_mae_perc)
        coords_zeros_maes.append(coords_zeros_mae)
        coords_mae_perc_zeross.append(coords_mae_perc_zeros)
        coords_non_zeros_maes.append(coords_non_zeros_mae)
        coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

        coords_pred = []
        frac_coords = []
        for i in range(coords_matx_pred.shape[-1]):
            coords_pred.append(coords_matx_pred[:,:,i,i])
            frac_coords.append(coords_matx[:,:,i,i])
        coords_pred = torch.stack(coords_pred).squeeze()
        frac_coords = torch.stack(frac_coords).squeeze()

        targets.append(frac_coords)
        preds.append(coords_pred)

        coords_loss.backward()
        optimizer.step()

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
    coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
    coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
    coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
    coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
    coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)
    
    targets = torch.stack(targets, dim=0)
    preds = torch.stack(preds, dim=0)

    print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords MAE: {}, Non-Zero Coords MAE: {}, Non-Zero Coords % MAE: {}'
        .format(epoch, lr, coords_losses, coords_maes, coords_non_zeros_maes, coords_non_zeros_mae_percs))

    all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs)

    return coords_losses, all_results, targets, preds

def test_loop_conv_vae(loader, model, coords_criterion, optimizer, epoch, device):
    coords_losses = []
    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (coords_matx, zeo_code) in enumerate(loader):
            coords_matx = coords_matx.to(device)

            coords_matx_pred = model(coords_matx)
            coords_loss = coords_criterion(coords_matx_pred, coords_matx)

            (coords_mae, coords_mae_perc, 
            coords_zeros_mae, coords_mae_perc_zeros, 
            coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_matx_pred, coords_matx)

            coords_losses.append(coords_loss.item())
            coords_maes.append(coords_mae)
            coords_mae_percs.append(coords_mae_perc)
            coords_zeros_maes.append(coords_zeros_mae)
            coords_mae_perc_zeross.append(coords_mae_perc_zeros)
            coords_non_zeros_maes.append(coords_non_zeros_mae)
            coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

            coords_pred = []
            frac_coords = []
            for i in range(coords_matx_pred.shape[-1]):
                coords_pred.append(coords_matx_pred[:,:,i,i])
                frac_coords.append(coords_matx[:,:,i,i])
            coords_pred = torch.stack(coords_pred).squeeze()
            frac_coords = torch.stack(frac_coords).squeeze()

            targets.append(frac_coords)
            preds.append(coords_pred)

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
        coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
        coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
        coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
        coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
        coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)
        
        targets = torch.stack(targets, dim=0)
        preds = torch.stack(preds, dim=0)

        print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords MAE: {}, Non-Zero Coords MAE: {}, Non-Zero Coords % MAE: {}'
            .format(epoch, lr, coords_losses, coords_maes, coords_non_zeros_maes, coords_non_zeros_mae_percs))

        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs)

        return coords_losses, all_results, targets, preds
