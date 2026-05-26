import torch
from torch import nn
import torch.nn.functional as F
import pickle as pk
import numpy as np
import time
import os
from utils import mae_perc_fn, classification_rate_onehot, plot_and_save_results_graphs

def train_test_vae(model, train_loader, val_loader, binned_coords = False, num_epochs = 3):
    """
    Trains and tests ALIGNN VAE.
    Saves prediction accuracy for atomic composition and coordinates by epoch in line graphs.
    """
    device = torch.device("cuda")
    model.to(device)

    ######## LOSS, OPTIMIZER, SCHEDULER ########
    if binned_coords:
        primary_coords_criterion = nn.CrossEntropyLoss()
        secondary_coords_criterion = nn.MSELoss(reduction = 'mean')
        coords_criterion = (primary_coords_criterion, secondary_coords_criterion)
    else:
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

        # train
        all_losses_train, all_results_train, targets_train, preds_train = train_loop_vae(train_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=binned_coords)
        losses_train, coords_losses_train, kl_div_losses_train, node_class_losses_train = all_losses_train
        if binned_coords == False:
            coords_mae_train, coords_mae_perc_train, coords_zeros_mae_train, coords_mae_perc_zeros_train, coords_non_zeros_mae_train, coords_non_zeros_mae_perc_train, tpr_train, tnr_train = all_results_train
        else:
            coords_true_rate, tpr, tnr = all_results_train
        
        # test
        all_losses_test, all_results_test, targets_test, preds_test = test_loop_vae(val_loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=binned_coords)
        losses_test, coords_losses_test, kl_div_losses_test, node_class_losses_test = all_losses_test
        if binned_coords == False:
            coords_mae_test, coords_mae_perc_test, coords_zeros_mae_test, coords_mae_perc_zeros_test, coords_non_zeros_mae_test, coords_non_zeros_mae_perc_test, tpr_test, tnr_test = all_results_test
        else:
            coords_true_rate, tpr, tnr = all_results_test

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

        print('#########EPOCH TIME: {}#########'.format(time.time()-t))

        if ((epoch == 0) or (epoch == (num_epochs-1))):
        	torch.save(targets_train, os.path.join(save_dir, "targets_train_epoch_{}.pt".format(epoch)))
        	torch.save(preds_train, os.path.join(save_dir, "preds_train_epoch_{}.pt".format(epoch)))
        	torch.save(targets_test, os.path.join(save_dir, "targets_test_epoch_{}.pt".format(epoch)))
        	torch.save(preds_test, os.path.join(save_dir, "preds_test_epoch_{}.pt".format(epoch)))

    # if not os.path.exists(save_dir):
    #     os.makedirs(save_dir)
    # plot_and_save_results_graphs(save_dir, results_dict)

def train_loop_vae(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    kl_div_losses = []
    losses = []

    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    coords_correct = 0
    coords_numel = 0

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.train()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    for batch_idx, (g, A, zeo_code) in enumerate(loader):
        g = g.to(device)
        frac_coords_all = g.ndata.pop('feats')

        optimizer.zero_grad()
        coords_pred_all, mu, sigma = model(g, frac_coords_all)
        if binned_coords:
            primary_coords_criterion, secondary_coords_criterion = coords_criterion
            coords_pred, frac_coords = coords_pred_all[:,:-1], frac_coords_all[:,:-1]
            coords_shape = int(frac_coords.shape[1]/3)
            x_pred, x = coords_pred[:,:coords_shape], frac_coords[:,:coords_shape]
            y_pred, y = coords_pred[:,coords_shape:2*coords_shape], frac_coords[:,coords_shape:2*coords_shape]
            z_pred, z = coords_pred[:,2*coords_shape:], frac_coords[:,2*coords_shape:]
            x_pred_class, x_class = torch.argmax(x_pred, dim=1, keepdim=True).float(), torch.argmax(x, dim=1, keepdim=True).float()
            y_pred_class, y_class = torch.argmax(y_pred, dim=1, keepdim=True).float(), torch.argmax(y, dim=1, keepdim=True).float()
            z_pred_class, z_class = torch.argmax(z_pred, dim=1, keepdim=True).float(), torch.argmax(z, dim=1, keepdim=True).float()
            primary_coords_loss = primary_coords_criterion(x_pred, x)+primary_coords_criterion(y_pred, y)+primary_coords_criterion(z_pred, z)
            secondary_coords_loss = secondary_coords_criterion(x_pred_class, x_class)+secondary_coords_criterion(y_pred_class, y_class)+secondary_coords_criterion(z_pred_class, z_class)
            alpha = 0.0
            coords_loss = (1.0-alpha)*primary_coords_loss + alpha*secondary_coords_loss

            pred_class = torch.cat([x_pred_class, y_pred_class, z_pred_class], dim=1)
            true_class = torch.cat([x_class, y_class, z_class], dim=1)
            coords_correct += torch.sum(pred_class == true_class).item()
            coords_numel += torch.numel(true_class)
            targets.append(pred_class)
            preds.append(true_class)
        else: 
            coords_pred, frac_coords = torch.sigmoid(coords_pred_all[:,:-1]), frac_coords_all[:,:-1]
            coords_loss = coords_criterion(coords_pred, frac_coords)
            (coords_mae, coords_mae_perc, 
            coords_zeros_mae, coords_mae_perc_zeros, 
            coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_pred, frac_coords)
            coords_maes.append(coords_mae)
            coords_mae_percs.append(coords_mae_perc)
            coords_zeros_maes.append(coords_zeros_mae)
            coords_mae_perc_zeross.append(coords_mae_perc_zeros)
            coords_non_zeros_maes.append(coords_non_zeros_mae)
            coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)
            targets.append(frac_coords)
            preds.append(coords_pred)

        node_classes_pred, node_classes = torch.sigmoid(coords_pred_all[:,-1:]), frac_coords_all[:,-1:]
        node_class_loss = node_class_criterion(node_classes_pred, node_classes)
        kl_div_loss = -0.01*torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2), axis = 1).mean()
        loss = coords_loss+node_class_loss+kl_div_loss

        num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(node_classes_pred, node_classes)
        total_true_positives += true_positives
        total_total_positives += total_positives
        total_true_negatives += true_negatives
        total_total_negatives += total_negatives
        
        coords_losses.append(coords_loss.item())
        kl_div_losses.append(kl_div_loss.item())
        node_class_losses.append(node_class_loss.item())
        losses.append(loss.item())

        loss.backward()
        optimizer.step()

    coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
    node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    losses = round(sum(losses)/len(losses), 4)

    tpr = round(total_true_positives/total_total_positives, 4)
    tnr = round(total_true_negatives/total_total_negatives, 4)

    if binned_coords==False:
        coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
        coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
        coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
        coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
        coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
        coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)
    
        all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
        all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
        targets = torch.stack(targets, dim=0)
        preds = torch.stack(preds, dim=0)

        print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {}, TNR: {}'
            .format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses, node_class_losses, tpr, tnr))
        return all_losses, all_results, targets, preds
    else:
        coords_true_rate = round(coords_correct/coords_numel, 4)
        all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
        all_results = (coords_true_rate, tpr, tnr)
        targets = torch.stack(targets, dim=0)
        preds = torch.stack(preds, dim=0)
        print('TRAIN - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords True Rate: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {}, TNR: {}'
            .format(epoch, lr, losses, coords_losses, coords_true_rate, kl_div_losses, node_class_losses, tpr, tnr))
        return all_losses, all_results, targets, preds

def test_loop_vae(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=False):
    coords_losses = []
    node_class_losses = []
    kl_div_losses = []
    losses = []

    coords_maes = []
    coords_mae_percs = []
    coords_zeros_maes = []
    coords_mae_perc_zeross = []
    coords_non_zeros_maes = []
    coords_non_zeros_mae_percs = []

    coords_correct = 0
    coords_numel = 0

    total_true_positives = 0
    total_total_positives = 0
    total_true_negatives = 0
    total_total_negatives = 0

    model.eval()
    targets = []
    preds = []
    lr = optimizer.param_groups[0]['lr']
    with torch.no_grad():
        for batch_idx, (g, A, zeo_code) in enumerate(loader):
            g = g.to(device)
            frac_coords_all = g.ndata.pop('feats')

            coords_pred_all, mu, sigma = model(g, frac_coords_all)
            if binned_coords:
                primary_coords_criterion, secondary_coords_criterion = coords_criterion
                coords_pred, frac_coords = coords_pred_all[:,:-1], frac_coords_all[:,:-1]
                coords_shape = int(frac_coords.shape[1]/3)
                x_pred, x = coords_pred[:,:coords_shape], frac_coords[:,:coords_shape]
                y_pred, y = coords_pred[:,coords_shape:2*coords_shape], frac_coords[:,coords_shape:2*coords_shape]
                z_pred, z = coords_pred[:,2*coords_shape:], frac_coords[:,2*coords_shape:]
                x_pred_class, x_class = torch.argmax(x_pred, dim=1, keepdim=True).float(), torch.argmax(x, dim=1, keepdim=True).float()
                y_pred_class, y_class = torch.argmax(y_pred, dim=1, keepdim=True).float(), torch.argmax(y, dim=1, keepdim=True).float()
                z_pred_class, z_class = torch.argmax(z_pred, dim=1, keepdim=True).float(), torch.argmax(z, dim=1, keepdim=True).float()
                primary_coords_loss = primary_coords_criterion(x_pred, x)+primary_coords_criterion(y_pred, y)+primary_coords_criterion(z_pred, z)
                secondary_coords_loss = secondary_coords_criterion(x_pred_class, x_class)+secondary_coords_criterion(y_pred_class, y_class)+secondary_coords_criterion(z_pred_class, z_class)
                alpha = 0.0
                coords_loss = (1.0-alpha)*primary_coords_loss + alpha*secondary_coords_loss
                
                pred_class = torch.cat([x_pred_class, y_pred_class, z_pred_class], dim=1)
                true_class = torch.cat([x_class, y_class, z_class], dim=1)
                coords_correct += torch.sum(pred_class == true_class).item()
                coords_numel += torch.numel(true_class)
                targets.append(pred_class)
                preds.append(true_class)
            else: 
                coords_pred, frac_coords = torch.sigmoid(coords_pred_all[:,:-1]), frac_coords_all[:,:-1]
                coords_loss = coords_criterion(coords_pred, frac_coords)
                (coords_mae, coords_mae_perc, 
                coords_zeros_mae, coords_mae_perc_zeros, 
                coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_pred, frac_coords)
                coords_maes.append(coords_mae)
                coords_mae_percs.append(coords_mae_perc)
                coords_zeros_maes.append(coords_zeros_mae)
                coords_mae_perc_zeross.append(coords_mae_perc_zeros)
                coords_non_zeros_maes.append(coords_non_zeros_mae)
                coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)
                targets.append(frac_coords)
                preds.append(coords_pred)

            node_classes_pred, node_classes = torch.sigmoid(coords_pred_all[:,-1:]), frac_coords_all[:,-1:]
            node_class_loss = node_class_criterion(node_classes_pred, node_classes)
            kl_div_loss = -0.01*torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2), axis = 1).mean()
            loss = coords_loss+node_class_loss+kl_div_loss

            num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(node_classes_pred, node_classes)
            total_true_positives += true_positives
            total_total_positives += total_positives
            total_true_negatives += true_negatives
            total_total_negatives += total_negatives
            
            coords_losses.append(coords_loss.item())
            kl_div_losses.append(kl_div_loss.item())
            node_class_losses.append(node_class_loss.item())
            losses.append(loss.item())

        coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
        node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
        kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
        losses = round(sum(losses)/len(losses), 4)

        tpr = round(total_true_positives/total_total_positives, 4)
        tnr = round(total_true_negatives/total_total_negatives, 4)

        if binned_coords==False:
            coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
            coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
            coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
            coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
            coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
            coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)
        
            all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
            all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
            targets = torch.stack(targets, dim=0)
            preds = torch.stack(preds, dim=0)

            print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {}, TNR: {}'
                .format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses, node_class_losses, tpr, tnr))
            return all_losses, all_results, targets, preds
        else:
            coords_true_rate = round(coords_correct/coords_numel, 4)
            all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
            all_results = (coords_true_rate, tpr, tnr)
            targets = torch.stack(targets, dim=0)
            preds = torch.stack(preds, dim=0)
            print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords True Rate: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {}, TNR: {}'
                .format(epoch, lr, losses, coords_losses, coords_true_rate, kl_div_losses, node_class_losses, tpr, tnr))
            return all_losses, all_results, targets, preds

# def test_loop_vae(loader, model, coords_criterion, node_class_criterion, optimizer, epoch, device, binned_coords=False):
#     coords_losses = []
#     node_class_losses = []
#     kl_div_losses = []
#     losses = []
#     coords_maes = []
#     coords_mae_percs = []
#     coords_zeros_maes = []
#     coords_mae_perc_zeross = []
#     coords_non_zeros_maes = []
#     coords_non_zeros_mae_percs = []

#     total_true_positives = 0
#     total_total_positives = 0
#     total_true_negatives = 0
#     total_total_negatives = 0

#     model.eval()
#     targets = []
#     preds = []
#     lr = optimizer.param_groups[0]['lr']
#     with torch.no_grad():
#         for batch_idx, (g, A, zeo_code) in enumerate(loader):
#             g = g.to(device)
#             frac_coords_all = g.ndata.pop('feats')
    
#             coords_pred_all, mu, sigma = model(g, frac_coords_all)
#             coords_pred, frac_coords = coords_pred_all[:,:-1], frac_coords_all[:,:-1]
#             if binned_coords:
#                 node_classes_pred, node_classes = torch.sigmoid(coords_pred_all[:,-1:]), frac_coords_all[:,-1:]
#             else: 
#                 node_classes_pred, node_classes = torch.sigmoid(coords_pred_all[:,-1:]), torch.sigmoid(frac_coords_all[:,-1:])
    
#             node_class_loss = node_class_criterion(node_classes_pred, node_classes)
#             coords_loss = 10*coords_criterion(coords_pred, frac_coords)
#             kl_div_loss = -0.01*torch.sum(1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2), axis = 1).mean()
#             loss = coords_loss+node_class_loss+kl_div_loss
    
#             (coords_mae, coords_mae_perc, 
#             coords_zeros_mae, coords_mae_perc_zeros, 
#             coords_non_zeros_mae, coords_non_zeros_mae_perc) = mae_perc_fn(coords_pred, frac_coords)
#             num_correct, numel, true_positives, total_positives, true_negatives, total_negatives = classification_rate_onehot(node_classes_pred, node_classes)
#             total_true_positives += true_positives
#             total_total_positives += total_positives
#             total_true_negatives += true_negatives
#             total_total_negatives += total_negatives
            
#             coords_losses.append(coords_loss.item())
#             kl_div_losses.append(kl_div_loss.item())
#             node_class_losses.append(node_class_loss.item())
#             losses.append(loss.item())
#             coords_maes.append(coords_mae)
#             coords_mae_percs.append(coords_mae_perc)
#             coords_zeros_maes.append(coords_zeros_mae)
#             coords_mae_perc_zeross.append(coords_mae_perc_zeros)
#             coords_non_zeros_maes.append(coords_non_zeros_mae)
#             coords_non_zeros_mae_percs.append(coords_non_zeros_mae_perc)

#             targets.append(frac_coords)
#             preds.append(coords_pred)
    
#         coords_losses = round(torch.mean(torch.tensor(coords_losses)).item(), 4)
#         coords_maes = round(torch.mean(torch.tensor(coords_maes)).item(), 4)
#         coords_mae_percs = round(torch.mean(torch.tensor(coords_mae_percs)).item(), 4)
#         coords_zeros_maes = round(torch.mean(torch.tensor(coords_zeros_maes)).item(), 4)
#         coords_mae_perc_zeross = round(torch.mean(torch.tensor(coords_mae_perc_zeross)).item(), 4)
#         coords_non_zeros_maes = round(torch.mean(torch.tensor(coords_non_zeros_maes)).item(), 4)
#         coords_non_zeros_mae_percs = round(torch.mean(torch.tensor(coords_non_zeros_mae_percs)).item(), 4)

#         node_class_losses = round(torch.mean(torch.tensor(node_class_losses)).item(), 4)
    
#         kl_div_losses = round(torch.mean(torch.tensor(kl_div_losses)).item(), 4)
    
#         losses = round(torch.mean(torch.tensor(losses)).item(), 4)
        
#         tpr = round(total_true_positives/total_total_positives, 4)
#         tnr = round(total_true_negatives/total_total_negatives, 4)
        
#         all_losses = (losses, coords_losses, kl_div_losses, node_class_losses)
#         all_results = (coords_maes, coords_mae_percs, coords_zeros_maes, coords_mae_perc_zeross, coords_non_zeros_maes, coords_non_zeros_mae_percs, tpr, tnr)
#         targets = torch.stack(targets, dim=0)
#         preds = torch.stack(preds, dim=0)
    
#         print('TEST - Epoch: {}, LR: {}, Loss: {}, Coords Loss: {}, Coords MAE: {}, KL Div Loss: {}, Node Class Loss: {}, TPR: {}, TNR: {}'
#             .format(epoch, lr, losses, coords_losses, coords_maes, kl_div_losses, node_class_losses, tpr, tnr))

        # return all_losses, all_results, targets, preds