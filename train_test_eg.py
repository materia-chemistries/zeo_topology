import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
from utils import mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs

def train_test_egae(model, train_loader, val_loader, binned_coords = False, num_epochs = 3):
    """
    Trains and tests ALIGNN VAE.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    device = torch.device("cuda")
    model.to(device)

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    coords_criterion = nn.MSELoss(reduction = 'mean')
    node_class_criterion = nn.BCELoss()
    params = model.parameters()
    model_total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001, weight_decay=1e-5)
    print(f"Number of parameters: {model_total_params}")

    ######## OPTIMIZATION LOOP ########
    save_dir = '/home/jupyter/zeo_topology/results/'
    results_dict = {
        'Frac Coords Loss': {'Train': [], 'Test': []},
        'Frac Coords MAE': {'Train': [], 'Test': []},
        'Frac Coords MAE Zeros': {'Train': [], 'Test': []},
        'Frac Coords MAE Non-Zeros': {'Train': [], 'Test': []},
        'Frac Coords % MAE Non-Zeros': {'Train': [], 'Test': []},
        'KL Div Loss': {'Train': [], 'Test': []},
        'Total Loss': {'Train': [], 'Test': []}
    }

    t0 = time.time()
    for epoch in range(num_epochs):
        t = time.time()
        train_init_time = time.time()

        # # train
        # all_losses_train, all_results_train, targets_train, preds_train = train_loop_vae(train_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=binned_coords)
        # losses_train, coords_losses_train, kl_div_losses_train, node_class_losses_train = all_losses_train
        # if binned_coords == False:
        #     coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, tpr_train, tnr_train = all_results_train
        # else:
        #     coords_true_rate, tpr, tnr = all_results_train
        
        # # test
        # all_losses_test, all_results_test, targets_test, preds_test = test_loop_vae(val_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=binned_coords)
        # losses_test, coords_losses_test, kl_div_losses_test, node_class_losses_test = all_losses_test
        # if binned_coords == False:
        #     coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, tpr_test, tnr_test = all_results_test
        # else:
        #     coords_true_rate, tpr, tnr = all_results_test

        # # store train and test results
        # results_dict['Frac Coords Loss']['Train'].append(coords_losses_train)
        # results_dict['Frac Coords Loss']['Test'].append(coords_losses_test)
        # results_dict['Frac Coords MAE']['Train'].append(coords_mae_train)
        # results_dict['Frac Coords MAE']['Test'].append(coords_mae_test)
        # results_dict['Frac Coords MAE Zeros']['Train'].append(coords_zeros_mae_train)
        # results_dict['Frac Coords MAE Zeros']['Test'].append(coords_zeros_mae_test)
        # results_dict['Frac Coords MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_train)
        # results_dict['Frac Coords MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_test)
        # results_dict['Frac Coords % MAE Non-Zeros']['Train'].append(coords_non_zeros_mae_perc_train)
        # results_dict['Frac Coords % MAE Non-Zeros']['Test'].append(coords_non_zeros_mae_perc_test)
        # results_dict['KL Div Loss']['Train'].append(kl_div_losses_train)
        # results_dict['KL Div Loss']['Test'].append(kl_div_losses_test)
        # results_dict['Total Loss']['Train'].append(losses_train)
        # results_dict['Total Loss']['Test'].append(losses_test)

        train_loop_egae(train_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device)
        test_loop_egae(val_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device)

        print('#########EPOCH TIME: {}#########'.format(time.time()-t))

        # if ((epoch == 0) or (epoch == (num_epochs-1))):
        # 	torch.save(targets_train, os.path.join(save_dir, "targets_train_epoch_{}.pt".format(epoch)))
        # 	torch.save(preds_train, os.path.join(save_dir, "preds_train_epoch_{}.pt".format(epoch)))
        # 	torch.save(targets_test, os.path.join(save_dir, "targets_test_epoch_{}.pt".format(epoch)))
        # 	torch.save(preds_test, os.path.join(save_dir, "preds_test_epoch_{}.pt".format(epoch)))

    # if not os.path.exists(save_dir):
    #     os.makedirs(save_dir)
    # plot_and_save_results_graphs(save_dir, results_dict)

def train_loop_egae(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    kl_div_losses = []
    losses = []
    # coords_maes = []
    # coords_mae_percs = []
    # coords_zeros_maes = []
    # coords_mae_perc_zeross = []
    # coords_non_zeros_maes = []
    # coords_non_zeros_mae_percs = []

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.train()
    # targets = []
    # preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (node_feats, frac_coords, edge_feats, adj, node_pairs, code) in enumerate(loader):
        optimizer.zero_grad()
        node_feats, frac_coords, edge_feats, adj = node_feats.to(device), frac_coords.to(device), edge_feats.to(device), adj.to(device)

        # print(edge_feats.unsqueeze(0).shape, edge_feats.unsqueeze(1).shape)
        adj_pred, coords_pred = model(node_feats, node_pairs, frac_coords, edge_attr=edge_feats)

        node_class_loss = node_class_criterion(adj_pred, adj)
        # coords_loss = 10*coords_criterion(coords_pred, frac_coords)
        # kl_div_loss = -0.01*torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2), axis = 1).mean()
        loss = node_class_loss#coords_loss+node_class_loss+kl_div_loss

        # (coords_mae, coords_mae_perc, 
        # coords_zeros_mae, coords_mae_perc_zeros, 
        # coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_pred, frac_coords)
        num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(adj_pred, adj)
        total_true_positives += true_positives
        total_total_positives += total_positives
        total_true_negatives += true_negatives
        total_total_negatives += total_negatives
        
        # coords_losses.append(coords_loss.item())
        # kl_div_losses.append(kl_div_loss.item())
        node_class_losses.append(node_class_loss.item())
        losses.append(loss.item())
        # coords_maes.append(coords_mae)
        # coords_mae_percs.append(coords_mae_perc)
        # coords_zeros_maes.append(coords_zeros_mae)
        # coords_mae_perc_zeross.append(coords_mae_perc_zeros)
        # coords_non_zeros_maes.append(coords_non_zeros_mae)
        # coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

        # targets.append(frac_coords)
        # preds.append(coords_pred)

        loss.backward()
        optimizer.step()
        # if batch_idx == 0:
            # print('Zeo code: {}, C: {}, b: {}, embedding: {}'.format(code, model.w.item(), model.b.item(), coords_pred))
            # print(adj_pred)

    # coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    # coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
    # coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
    # coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
    # coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
    # coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
    # coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)

    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)

    # kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)

    losses = round(torch.mean(torch.tensor(losses)).item(), 4)
    
    tpr = round(total_true_positives/total_total_positives, 4)
    tnr = round(total_true_negatives/total_total_negatives, 4)
    
    # all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
    # all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
    # targets = torch.stack(targets, dim=0)
    # preds = torch.stack(preds, dim=0)
    coords_losses, coords_maes, kl_div_losses = None, None, None
    print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {} ({}/{}), TNR: {} ({}/{})'
            .format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses, node_class_losses, tpr, total_true_positives, total_total_positives, tnr, total_true_negatives, total_total_negatives))

    # return all_losses, all_results, targets, preds

def test_loop_egae(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    kl_div_losses = []
    losses = []
    # coords_maes = []
    # coords_mae_percs = []
    # coords_zeros_maes = []
    # coords_mae_perc_zeross = []
    # coords_non_zeros_maes = []
    # coords_non_zeros_mae_percs = []

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.eval()
    # targets = []
    # preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (node_feats, frac_coords, edge_feats, adj, node_pairs, code) in enumerate(loader):
            node_feats, frac_coords, edge_feats, adj = node_feats.to(device), frac_coords.to(device), edge_feats.to(device), adj.to(device)

            adj_pred, coords_pred = model(node_feats, node_pairs, frac_coords, edge_attr=edge_feats)
    
            node_class_loss = node_class_criterion(adj_pred, adj)
            # coords_loss = 10*coords_criterion(coords_pred, frac_coords)
            # kl_div_loss = -0.01*torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2), axis = 1).mean()
            loss = node_class_loss#coords_loss+node_class_loss+kl_div_loss
    
            # (coords_mae, coords_mae_perc, 
            # coords_zeros_mae, coords_mae_perc_zeros, 
            # coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_pred, frac_coords)
            num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(adj_pred, adj)
            total_true_positives += true_positives
            total_total_positives += total_positives
            total_true_negatives += true_negatives
            total_total_negatives += total_negatives
            
            # coords_losses.append(coords_loss.item())
            # kl_div_losses.append(kl_div_loss.item())
            node_class_losses.append(node_class_loss.item())
            losses.append(loss.item())
            # coords_maes.append(coords_mae)
            # coords_mae_percs.append(coords_mae_perc)
            # coords_zeros_maes.append(coords_zeros_mae)
            # coords_mae_perc_zeross.append(coords_mae_perc_zeros)
            # coords_non_zeros_maes.append(coords_non_zeros_mae)
            # coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

            # targets.append(frac_coords)
            # preds.append(coords_pred)
            # if batch_idx == 0:
                # print('Zeo code: {}, C: {}, b: {}, embedding: {}'.format(code, model.w.item(), model.b.item(), coords_pred))
                # print(adj_pred)
    
        # coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        # coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
        # coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
        # coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
        # coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
        # coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
        # coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)

        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    
        # kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    
        losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
        tpr = round(total_true_positives/total_total_positives, 4)
        tnr = round(total_true_negatives/total_total_negatives, 4)
        
        # all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
        # all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
        # targets = torch.stack(targets, dim=0)
        # preds = torch.stack(preds, dim=0)
        coords_losses, coords_maes, kl_div_losses = None, None, None
        print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {} ({}/{}), TNR: {} ({}/{})'
            .format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses, node_class_losses, tpr, total_true_positives, total_total_positives, tnr, total_true_negatives, total_total_negatives))

        # return all_losses, all_results, targets, preds