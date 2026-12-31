import os
import math
import warnings
import json
import time
from contextlib import nullcontext
import torch
import torch.distributed as dist
import numpy as np
import pandas as pd
import torchvision
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, roc_auc_score
from tqdm import tqdm
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel

from datetime import datetime

from modules.loss import *
from modules.scheduler import *
from utils.func import save_weights, print_msg, inverse_normalize, select_target_type, matplotlib_roccurve, matplotlib_prec_recall_curve, plot_conf_matrix

# hooks function to get the final activation for sparsity regularization
points = [(0.05, 0.80), (0.20, 0.85)] # (TNR, TPR) humain performaces on DR grading
activation = {}
def get_activation(name, version):
    def hook(model, input, output):
        if version == 'v2':
            activation[name] = output
        else:
            activation[name] = input
    return hook


def _finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


def classification_metrics_from_arrays(probabilities, targets, num_classes):
    """Compute the APTOS grading metrics shared with the SoftCAM/SegRDNet runs."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64).reshape(-1)
    if probabilities.ndim != 2 or probabilities.shape != (len(targets), num_classes):
        raise ValueError(
            f'Expected probabilities [N, {num_classes}] and targets [N]; '
            f'got {probabilities.shape} and {targets.shape}.'
        )
    labels = np.arange(num_classes)
    predicted = probabilities.argmax(axis=1)
    cm = confusion_matrix(targets, predicted, labels=labels)
    report = classification_report(
        targets, predicted, labels=labels,
        target_names=[f'grade_{grade}' for grade in labels],
        output_dict=True, zero_division=0,
    )
    report = {
        label: (
            {name: (int(value) if name == 'support' else _finite_float(value))
             for name, value in scores.items()}
            if isinstance(scores, dict) else _finite_float(scores)
        )
        for label, scores in report.items()
    }
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted_count = cm.sum(axis=0).astype(np.float64)
    fp = predicted_count - tp
    fn = support - tp
    tn = cm.sum() - tp - fp - fn
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    specificity = np.divide(tn, tn + fp, out=np.zeros_like(tp), where=(tn + fp) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)

    auc_per_class = []
    for grade in labels:
        binary_targets = (targets == grade).astype(np.int64)
        if np.unique(binary_targets).size < 2:
            auc_per_class.append(None)
        else:
            auc_per_class.append(_finite_float(roc_auc_score(binary_targets, probabilities[:, grade])))
    valid_auc = [value for value in auc_per_class if value is not None]

    return {
        'qwk': _finite_float(cohen_kappa_score(targets, predicted, weights='quadratic')),
        'kappa': _finite_float(cohen_kappa_score(targets, predicted)),
        'accuracy': _finite_float(np.mean(predicted == targets)),
        'accuracy_macro': _finite_float(np.mean(recall)),
        'accuracy_per_class': [_finite_float(value) for value in recall],
        'auc_macro': _finite_float(np.mean(valid_auc)) if valid_auc else None,
        'auc_per_class': auc_per_class,
        'classification_dice_macro': _finite_float(np.mean(f1)),
        'classification_dice_per_class': [_finite_float(value) for value in f1],
        'precision_macro': _finite_float(np.mean(precision)),
        'precision_weighted': _finite_float(report['weighted avg']['precision']),
        'precision_per_class': [_finite_float(value) for value in precision],
        'recall_macro': _finite_float(np.mean(recall)),
        'recall_weighted': _finite_float(report['weighted avg']['recall']),
        'recall_per_class': [_finite_float(value) for value in recall],
        'specificity_macro': _finite_float(np.mean(specificity)),
        'specificity_per_class': [_finite_float(value) for value in specificity],
        'f1_macro': _finite_float(np.mean(f1)),
        'f1_weighted': _finite_float(report['weighted avg']['f1-score']),
        'f1_per_class': [_finite_float(value) for value in f1],
        'support_per_class': [int(value) for value in support],
        'predicted_count_per_class': [int(value) for value in predicted_count],
        'confusion_matrix': cm.astype(int).tolist(),
        'classification_report': report,
    }


def classification_metrics_from_estimator(estimator, num_classes, gather_distributed=False,
                                           expected_count=None):
    probabilities = torch.cat(estimator.multiclass_prediction, dim=0).numpy()
    targets = torch.cat(estimator.multiclass_target, dim=0).numpy()
    distributed = dist.is_available() and dist.is_initialized()
    if gather_distributed and distributed:
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, (probabilities, targets))
        probabilities = np.concatenate([item[0] for item in gathered], axis=0)
        targets = np.concatenate([item[1] for item in gathered], axis=0)
        # Trim DistributedSampler padding if it remains after batch drop-last handling.
        if expected_count is not None and len(targets) > expected_count:
            probabilities = probabilities[:expected_count]
            targets = targets[:expected_count]
    return classification_metrics_from_arrays(probabilities, targets, num_classes)


def _metric_text(value, precision=3):
    return 'n/a' if value is None else f'{value:.{precision}f}'


def _print_epoch_summary(epoch, epochs, seconds, learning_rate, train_metrics, val_metrics,
                         train_loss, train_ce_loss, train_l1_penalty, val_loss, bin_accuracy,
                         train_map_stats, val_map_stats):
    print(f'ep {epoch:02d}/{epochs:02d} | lr {learning_rate:.2e} | {seconds:.0f}s')
    print(
        f'loss | train total {train_loss:.4f} (CE {train_ce_loss:.4f} + '
        f'L1 {train_l1_penalty:.6f}) | val CE {val_loss:.4f}'
    )
    print(
        'train: qwk {qwk} acc {acc} dice {dice} auc {auc} | '
        'val: qwk {vqwk} acc {vacc} dice {vdice} auc {vauc} kappa {kappa}'.format(
            qwk=_metric_text(train_metrics['qwk']), acc=_metric_text(train_metrics['accuracy']),
            dice=_metric_text(train_metrics['classification_dice_macro']),
            auc=_metric_text(train_metrics['auc_macro']),
            vqwk=_metric_text(val_metrics['qwk']), vacc=_metric_text(val_metrics['accuracy']),
            vdice=_metric_text(val_metrics['classification_dice_macro']),
            vauc=_metric_text(val_metrics['auc_macro']), kappa=_metric_text(val_metrics['kappa']),
        )
    )
    print('val recall by grade: ' + str([round(v, 3) for v in val_metrics['recall_per_class']]))
    print('val predicted count by grade: ' + str(val_metrics['predicted_count_per_class']))
    print(f'val binary accuracy (grade >= 2): {_metric_text(bin_accuracy)}')
    if train_map_stats and val_map_stats:
        print(
            'activation maps | train mean|A| {:.4f}, frac>0 {:.4f} | '
            'val mean|A| {:.4f}, frac>0 {:.4f}'.format(
                train_map_stats['mean_abs'], train_map_stats['frac_positive'],
                val_map_stats['mean_abs'], val_map_stats['frac_positive'],
            )
        )
    for grade, support in enumerate(val_metrics['support_per_class']):
        print(
            f'  grade {grade}: precision {_metric_text(val_metrics["precision_per_class"][grade])} '
            f'recall {_metric_text(val_metrics["recall_per_class"][grade])} '
            f'specificity {_metric_text(val_metrics["specificity_per_class"][grade])} '
            f'F1/Dice {_metric_text(val_metrics["f1_per_class"][grade])} '
            f'AUC {_metric_text(val_metrics["auc_per_class"][grade])} '
            f'support {support}'
        )
    print('val confusion matrix (rows = true grade, columns = predicted grade):')
    for row in val_metrics['confusion_matrix']:
        print('  ' + ' '.join(f'{value:5d}' for value in row))

def train(cfg, model, train_dataset, val_dataset, estimator, logger=None, wandb_run=None):
    
    device = cfg.base.device
    optimizer = initialize_optimizer(cfg, model)
    weighted_sampler = initialize_sampler(cfg, train_dataset)
    lr_scheduler, warmup_scheduler = initialize_lr_scheduler(cfg, optimizer)
    loss_function, loss_weight_scheduler = initialize_loss(cfg, train_dataset)
    train_loader, val_loader = initialize_dataloader(cfg, train_dataset, val_dataset, weighted_sampler)

    print('train loader size: ', len(train_loader))
    print('val loader size: ', len(val_loader))

    save_path = cfg.save_paths.model 
    
    # start training
    model.train()

    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    is_main = rank == 0
    bare_model = model.module if isinstance(model, DistributedDataParallel) else model

    if 'bagnet' in cfg.train.network:
        print('BagNet version: ', cfg.train.version)
        print('Training BagNet {} with spasity constraint: {}'.format(cfg.train.version, cfg.train.sparsity))
        if cfg.train.sparsity: # this define how to get the activation for regularization/sparsity
            if cfg.train.version == 'v2': # get the output of a given layer
                bare_model.conv2.register_forward_hook(get_activation('avgpool', version='v2'))
            else: # how to get the input of the FC layer to regularize on it
                bare_model.fc.register_forward_hook(get_activation('avgpool', version='v1'))

    max_indicator, max_bin_indicator, max_auc, max_sens, max_spe, max_pre = -1, -1, -1, -1, -1, -1
    min_loss_indicator = 10
    kappa_indicator = -10
    avg_loss, avg_val_loss, avg_acc, avg_kappa, avg_bin_acc = 0, 0, 0, 0, 0
    train_loss, train_acc, train_kappa, lr, train_bin_acc   = [], [], [], [],[]
    val_loss, val_acc, val_kappa, val_bin_acc = [], [], [], []
    train_auc, train_auprc, train_sens, train_prec, train_spec = [], [], [], [], []
    val_auc, val_auprc, val_sens, val_prec, val_spec = [], [], [], [], []
    epoch_records = []

    # batch reg loss params to monitor the regularization contribution
    CE_loss, l1_reg, reg = [], [], []
    # epoch reg saving
    e_CE_loss, e_reg, e_l1_reg = [], [], []

    micro_batch_size = int(getattr(cfg.train, 'micro_batch_size', cfg.train.batch_size))
    world_size = dist.get_world_size() if distributed else 1
    log_interval = max(1, int(getattr(cfg.train, 'log_interval', 20)))
    accumulation_steps = max(1, math.ceil(cfg.train.batch_size / (micro_batch_size * world_size)))
    amp_enabled = bool(getattr(cfg.train, 'amp', False)) and torch.device(device).type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    else:  # Compatibility with the repository's older pinned PyTorch version.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=FutureWarning, message='.*torch.cuda.amp.GradScaler.*')
            scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    for epoch in range(1, cfg.train.epochs + 1):
        epoch_start = time.time()
        # resampling weight update
        if weighted_sampler:
            weighted_sampler.step()
        elif isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        # update loss weights
        if loss_weight_scheduler:
            weight = loss_weight_scheduler.step()
            loss_function.weight = weight.to(device)

        # warmup scheduler update
        if warmup_scheduler and not warmup_scheduler.is_finish():
            warmup_scheduler.step()

        epoch_loss, epoch_CE_loss, epoch_act_map, epoch_l1_reg = 0, 0, 0, 0
        avg_epoch_l1_reg, avg_act_map, avg_CE_loss = 0, 0, 0
        activation_abs_total = activation_positive_total = activation_sample_count = 0.0

        estimator.reset()
        # Match the other APTOS trainers: emit a compact summary after each epoch,
        # not a refreshed progress line for every batch.
        progress = tqdm(enumerate(train_loader), disable=True)
        optimizer.zero_grad(set_to_none=True)
        for step, train_data in progress:
            X, y = train_data
            X, y = X.to(device), y.to(device)
            y = select_target_type(y, cfg.train.criterion)

            accumulation_slot = step % accumulation_steps
            group_start = step - accumulation_slot
            group_size = min(accumulation_steps, len(train_loader) - group_start)
            sync_now = accumulation_slot + 1 == group_size
            sync_context = model.no_sync() if distributed and not sync_now else nullcontext()

            with sync_context:
                with torch.autocast(
                    device_type='cuda', dtype=torch.float16, enabled=amp_enabled
                ):
                    y_pred = model(X)
                    ce_loss = loss_function(y_pred, y)

                    if cfg.train.sparsity:
                        linear_fts = activation['avgpool']
                        batch_count = X.size(0)
                        activation_abs_total += linear_fts.detach().float().abs().mean().item() * batch_count
                        activation_positive_total += (linear_fts.detach() > 0).float().mean().item() * batch_count
                        activation_sample_count += batch_count
                        # Accumulate the activation penalty in fp32 under AMP;
                        # summing a large fp16 map can overflow before scaling.
                        # Sum evidence magnitudes per image, then average the batch.
                        # Indexing [0] here regularized only the first image.
                        sparsity_constraint = linear_fts.float().abs().flatten(1).sum(dim=1).mean()

                        # batch loss
                        if cfg.train.batch_reg_record:
                            l = ce_loss; epoch_CE_loss += l.item(); CE_loss.append(l.item())
                            avg_CE_loss = epoch_CE_loss / (step +1)

                            l1_reg.append(sparsity_constraint.item()); epoch_act_map += sparsity_constraint.item()
                            avg_act_map = epoch_act_map / (step +1)

                            reg_ = cfg.train.lambda_l1 * sparsity_constraint; reg.append(reg_.item())
                            epoch_l1_reg += reg_.item()
                            avg_epoch_l1_reg = epoch_l1_reg / (step +1)

                        loss = ce_loss + (cfg.train.lambda_l1 * sparsity_constraint)
                    else:
                        loss = ce_loss

                    scaled_loss = loss / group_size
                # Every microbatch must contribute gradients. Keep backward
                # inside DDP's no_sync context when accumulating, but outside
                # autocast so the scaler handles the scaled loss normally.
                scaler.scale(scaled_loss).backward()

            if step % log_interval == 0:
                ce_for_log = ce_loss.detach().to(device=device, dtype=torch.float32).clone()
                if distributed:
                    dist.all_reduce(ce_for_log, op=dist.ReduceOp.SUM)
                    ce_for_log /= world_size
                if is_main:
                    print(
                        f'ep {epoch - 1:02d} [{step}/{len(train_loader)}] '
                        f'ce {ce_for_log.item():.3f}',
                        flush=True,
                    )
            if cfg.train.sparsity:
                # The hook stores a graph-connected activation tensor; release it
                # after backward so it does not overlap the next forward pass.
                activation.pop('avgpool', None)
                del linear_fts, sparsity_constraint

            if sync_now:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # metrics
            epoch_loss += loss.item()
            avg_loss = epoch_loss / (step + 1)
            estimator.update(y_pred, y)
            avg_acc, avg_bin_acc = estimator.get_accuracy(6)
            if not cfg.data.binary:
                avg_kappa = estimator.get_kappa(6)

            # visualize samples
            if cfg.train.sample_view and step % cfg.train.sample_view_interval == 0:
                samples = torchvision.utils.make_grid(X)
                samples = inverse_normalize(samples, cfg.data.mean, cfg.data.std)
                logger.add_image('input samples', samples, 0, dataformats='CHW')

            if cfg.data.binary:
                progress.set_description(
                    'epoch: [{} / {}], loss: {:.6f}, acc: {:.4f}'.format(epoch, cfg.train.epochs, avg_loss, avg_acc) )
            else:
                progress.set_description(
                    'epoch: [{} / {}], loss: {:.6f}, acc: {:.4f}, kappa: {:.4f}, bin_acc: {:.4f}'
                    .format(epoch, cfg.train.epochs, avg_loss, avg_acc, avg_kappa, avg_bin_acc) )

        if distributed:
            # Aggregate training confusion counts so epoch metrics describe the
            # full training split, not only rank 0's shard.
            confusion = torch.as_tensor(estimator.conf_mat, device=device, dtype=torch.int64)
            dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
            estimator.conf_mat = confusion.cpu().numpy()
            bin_confusion = torch.as_tensor(estimator.bin_conf_mat, device=device, dtype=torch.int64)
            dist.all_reduce(bin_confusion, op=dist.ReduceOp.SUM)
            estimator.bin_conf_mat = bin_confusion.cpu().numpy()
            estimator.correct = int(estimator.conf_mat.trace())
            estimator.bin_correct = int(estimator.bin_conf_mat.trace())
            estimator.num_samples = int(estimator.conf_mat.sum())
            avg_acc, avg_bin_acc = estimator.get_accuracy(6)
            if not cfg.data.binary:
                avg_kappa = estimator.get_kappa(6)

            epoch_values = torch.tensor(
                [epoch_loss, float(len(train_loader))], device=device, dtype=torch.float64
            )
            dist.all_reduce(epoch_values, op=dist.ReduceOp.SUM)
            avg_loss = (epoch_values[0] / epoch_values[1]).item()
            regularization_values = torch.tensor(
                [epoch_CE_loss, epoch_l1_reg, float(len(train_loader)),
                 activation_abs_total, activation_positive_total, activation_sample_count],
                device=device, dtype=torch.float64,
            )
            dist.all_reduce(regularization_values, op=dist.ReduceOp.SUM)
            if cfg.train.batch_reg_record:
                avg_CE_loss = (regularization_values[0] / regularization_values[2]).item()
                avg_sparse_penalty = (regularization_values[1] / regularization_values[2]).item()
            else:
                avg_CE_loss, avg_sparse_penalty = avg_loss, 0.0
            if activation_sample_count:
                train_map_stats = {
                    'mean_abs': (regularization_values[3] / regularization_values[5]).item(),
                    'frac_positive': (regularization_values[4] / regularization_values[5]).item(),
                }
            else:
                train_map_stats = None
        elif cfg.train.batch_reg_record:
            avg_CE_loss = epoch_CE_loss / max(1, len(train_loader))
            avg_sparse_penalty = epoch_l1_reg / max(1, len(train_loader))
            train_map_stats = (
                {
                    'mean_abs': activation_abs_total / activation_sample_count,
                    'frac_positive': activation_positive_total / activation_sample_count,
                }
                if activation_sample_count else None
            )
        else:
            avg_CE_loss, avg_sparse_penalty = avg_loss, 0.0
            train_map_stats = None

        train_metrics = None
        if not cfg.data.binary:
            train_metrics = classification_metrics_from_estimator(
                estimator, cfg.data.num_classes, gather_distributed=True,
                expected_count=len(train_dataset),
            )
            avg_acc = train_metrics['accuracy']
            avg_kappa = train_metrics['qwk']
        
        # Binary metrics: after a complete epoch
        if cfg.data.binary:
            list_auc, list_auprc, list_others = estimator.get_auc_auprc(6)
            t_auc, train_fpr, train_tpr = list_auc
            t_auprc, train_prec_tab, train_sens_tab = list_auprc
            t_sens, t_prec, t_spec, t_cm = list_others

            message = '{} => epoch: [{} / {}], loss: {:.4f}, acc: {:.4f}, auc: {:.4f}, auprc: {:.4f}'
            #progress.set_description(message.format('Training', epoch, cfg.train.epochs, avg_loss, avg_acc, t_auc, t_auprc))
            print(message.format('Training', epoch, cfg.train.epochs, avg_loss, avg_acc, t_auc, t_auprc))

        if cfg.train.sparsity and is_main: # batch records are rank-0 shard diagnostics
            df2 = pd.DataFrame({'epoch_loss': CE_loss, 'epoch_reg': l1_reg, 'epoch_l1_reg': reg})
            df2.to_csv(os.path.join(save_path, 'summarize_epoch.csv'), index=False)

        # validation performance
        if epoch % cfg.train.eval_interval == 0:
            eval(cfg, model, val_loader, estimator, loss_function)
            acc, bin_acc = estimator.get_accuracy(6)
            loss_ = estimator.get_val_loss(6)
            if not cfg.data.binary:
                val_metrics = classification_metrics_from_estimator(
                    estimator, cfg.data.num_classes
                )
                val_metrics['loss'] = float(loss_)
                val_metrics['binary_accuracy_grade_ge_threshold'] = float(bin_acc)
                val_metrics['activation_map_stats'] = getattr(estimator, 'activation_map_stats', None)
                acc = val_metrics['accuracy']
                kappa = val_metrics['qwk']
            else:
                list_auc, list_auprc, list_others = estimator.get_auc_auprc(6)
                v_auc, val_fpr, val_tpr = list_auc
                v_auprc, val_prec_tab, val_sens_tab = list_auprc
                v_sens, v_prec, v_spec, v_cm = list_others
            
            if cfg.data.binary:
                print('{} => epoch {}/{} validation accuracy: {}, auc: {}, auprc: {}'.format(
                    datetime.now().strftime('%d-%m-%Y_%H:%M:%S'), epoch,
                    cfg.train.epochs, acc, v_auc, v_auprc,
                ))
            else:
                val_metrics['binary_accuracy_grade_ge_threshold'] = float(bin_acc)
            
            if logger:
                logger.add_scalar('validation loss', loss_, epoch)
                logger.add_scalar('validation accuracy', acc, epoch)
            
                if cfg.data.binary:
                    logger.add_scalar('validation AUC', v_auc, epoch)
                    logger.add_scalar('validation AUPRC', v_auprc, epoch)
                    logger.add_scalar('validation sensitivity', v_sens, epoch)
                    logger.add_scalar('validation specificity', v_spec, epoch)
                    logger.add_scalar('validation precision', v_prec, epoch)

                    if cfg.data.num_classes != 2:
                        logger.add_scalar('validation bin accuracy', bin_acc, epoch)
                        val_bin_acc.append(bin_acc)                    

                    fig = matplotlib_roccurve([(train_fpr, train_tpr), (val_fpr, val_tpr)], 
                                            labels=['train', 'val'],
                                            points=points,
                                            point_labels=['WP BDA', 'WP NHS'])
                    logger.add_figure('roc_curves', fig, epoch)

                    prec_sens_fig = matplotlib_prec_recall_curve([(train_sens_tab, train_prec_tab), (val_sens_tab, val_prec_tab)], 
                                            labels=['train', 'val'])
                    logger.add_figure('precision_recall_curves', prec_sens_fig, epoch)

                    cm_fig_valid = plot_conf_matrix(v_cm)
                    logger.add_figure('validation confusion matrix', cm_fig_valid.figure, epoch)

                    val_auc.append(v_auc); val_auprc.append(v_auprc); val_sens.append(v_sens)
                    val_spec.append(v_spec); val_prec.append(v_prec)
                else:
                    logger.add_scalar('validation kappa', kappa, epoch)
                    val_kappa.append(kappa);
                for metric_name in (
                    'qwk', 'kappa', 'accuracy', 'accuracy_macro', 'auc_macro',
                    'classification_dice_macro', 'precision_macro', 'precision_weighted',
                    'recall_macro', 'recall_weighted', 'specificity_macro', 'f1_macro', 'f1_weighted',
                ):
                    metric_value = val_metrics.get(metric_name)
                    if metric_value is not None:
                        logger.add_scalar(f'validation/{metric_name}', metric_value, epoch)
                logger.add_scalar('validation/binary_accuracy_grade_ge_threshold', bin_acc, epoch)
                if val_metrics.get('activation_map_stats') is not None:
                    logger.add_scalar('validation/maps_mean_abs', val_metrics['activation_map_stats']['mean_abs'], epoch)
                    logger.add_scalar('validation/maps_fraction_positive', val_metrics['activation_map_stats']['frac_positive'], epoch)
                for grade in range(cfg.data.num_classes):
                    for metric_name, values in (
                        ('auc', val_metrics['auc_per_class']),
                        ('accuracy', val_metrics['accuracy_per_class']),
                        ('precision', val_metrics['precision_per_class']),
                        ('recall', val_metrics['recall_per_class']),
                        ('specificity', val_metrics['specificity_per_class']),
                        ('f1', val_metrics['f1_per_class']),
                        ('classification_dice', val_metrics['classification_dice_per_class']),
                    ):
                        metric_value = values[grade]
                        if metric_value is not None:
                            logger.add_scalar(f'validation/grade_{grade}/{metric_name}', metric_value, epoch)

            val_loss.append(loss_); val_acc.append(acc)             

            # save model
            (indicator, bin_indicator) = (kappa, bin_kappa) if cfg.train.kappa_prior else (acc, bin_acc)
            if indicator > max_indicator:
                print('save the best model. \n Epoch: {}, acc. {} \n'.format(epoch, indicator))
                #save_weights(model, os.path.join(cfg.base.save_path, 'best_validation_weights_epoch{}_acc_{}.pt'.format(epoch, indicator)))
                if is_main:
                    save_weights(model, os.path.join(save_path, 'best_validation_weights_acc.pt'))
                max_indicator = indicator
                #print_msg('Best in validation set. Model save at {}'.format(save_path))

            if (bin_indicator > max_bin_indicator) and (not cfg.data.binary):
                print('save the best model. Epoch: \n {}, bin. acc. {} \n'.format(epoch, bin_indicator))
                #save_weights(model, os.path.join(cfg.base.save_path, 'best_validation_weights_epoch{}_acc_{}.pt'.format(epoch, indicator)))
                if is_main:
                    save_weights(model, os.path.join(save_path, 'best_validation_weights_bin_acc.pt'))
                max_bin_indicator = bin_indicator
                #print_msg('Best in validation set. Model save at {}'.format(save_path))

            if min_loss_indicator > loss_:
                print('save the best model based on loss. \n Epoch: {}, loss. {} \n'.format(epoch, loss_))
                if is_main:
                    save_weights(model, os.path.join(save_path, 'best_validation_weights_loss.pt'))
                min_loss_indicator = loss_
                #print_msg('Best in validation set on the loss. Model save at {}'.format(save_path))

            if cfg.data.binary:
                if v_auc > max_auc:
                    print('save the best model based on the best AUC. \n Epoch: {}, AUC. {} \n'.format(epoch, v_auc))
                    if is_main:
                        save_weights(model, os.path.join(save_path, 'best_validation_weights_auc.pt'))
                    max_auc = v_auc

                if v_sens > max_sens:
                    print('save the best model based on the best Sensitivity. \n Epoch: {}, Sensitivity. {} \n'.format(epoch, v_sens))
                    if is_main:
                        save_weights(model, os.path.join(save_path, 'best_validation_weights_sens.pt'))
                    max_sens = v_sens

                if v_spec > max_spe:
                    print('save the best model based on the best Specificity. \n Epoch: {}, Specificity. {} \n'.format(epoch, v_spec))
                    if is_main:
                        save_weights(model, os.path.join(save_path, 'best_validation_weights_spec.pt'))
                    max_spe = v_spec

                if v_prec > max_pre:
                    print('save the best model based on the best Precision. \n Epoch: {}, Precision. {} \n'.format(epoch, v_prec))
                    if is_main:
                        save_weights(model, os.path.join(save_path, 'best_validation_weights_prec.pt'))
                    max_pre = v_prec
            else:
                # save model                
                if kappa > kappa_indicator:
                    print('save the best model based on Kappa. Epoch: {}, kappa. {}'.format(epoch, kappa))
                    if is_main:
                        save_weights(model, os.path.join(save_path, 'best_validation_weights_kappa.pt'))
                    kappa_indicator = kappa
                    print_msg('Best in validation set on the kappa. Model save at {}'.format(save_path))

        '''
        if epoch % cfg.train.save_interval == 0:
            save_weights(model, os.path.join(cfg.base.save_path, 'epoch_{}.pt'.format(epoch)))
        '''

        # update learning rate
        curr_lr = optimizer.param_groups[0]['lr']
        if lr_scheduler and (not warmup_scheduler or warmup_scheduler.is_finish()):
            if cfg.solver.lr_scheduler == 'reduce_on_plateau':
                lr_scheduler.step(avg_loss)
            else:
                lr_scheduler.step()

        # record
        if logger:
            logger.add_scalar('training loss', avg_loss, epoch)
            logger.add_scalar('training/cross_entropy_loss', avg_CE_loss, epoch)
            logger.add_scalar('training/sparsity_penalty', avg_sparse_penalty, epoch)
            logger.add_scalar('training accuracy', avg_acc, epoch)
            logger.add_scalar('learning rate', curr_lr, epoch)
            if train_map_stats is not None:
                logger.add_scalar('training/maps_mean_abs', train_map_stats['mean_abs'], epoch)
                logger.add_scalar('training/maps_fraction_positive', train_map_stats['frac_positive'], epoch)

            if cfg.data.binary:
                logger.add_scalar('training AUC', t_auc, epoch)
                logger.add_scalar('training AUPRC', t_auprc, epoch)
                logger.add_scalar('training sensitivity', t_sens, epoch)
                logger.add_scalar('training specificity', t_spec, epoch)
                logger.add_scalar('training precision', t_prec, epoch)

                if cfg.data.num_classes != 2:                
                    logger.add_scalar('training bin accuracy', avg_bin_acc, epoch)
                    train_bin_acc.append(avg_bin_acc)

                cm_fig_train = plot_conf_matrix(t_cm)
                logger.add_figure('training confusion matrix', cm_fig_train.figure, epoch)

                train_auc.append(t_auc); train_auprc.append(t_auprc) 
                train_sens.append(t_sens); train_spec.append(t_spec); train_prec.append(t_prec)
            else:
                logger.add_scalar('training kappa', avg_kappa, epoch)
                logger.add_scalar('training/binary_accuracy_grade_ge_threshold', avg_bin_acc, epoch)
                train_kappa.append(avg_kappa)
                for metric_name in (
                    'qwk', 'kappa', 'accuracy', 'accuracy_macro', 'auc_macro',
                    'classification_dice_macro', 'precision_macro', 'precision_weighted',
                    'recall_macro', 'recall_weighted', 'specificity_macro', 'f1_macro', 'f1_weighted',
                ):
                    metric_value = train_metrics.get(metric_name)
                    if metric_value is not None:
                        logger.add_scalar(f'training/{metric_name}', metric_value, epoch)
                for grade in range(cfg.data.num_classes):
                    for metric_name, values in (
                        ('auc', train_metrics['auc_per_class']),
                        ('accuracy', train_metrics['accuracy_per_class']),
                        ('precision', train_metrics['precision_per_class']),
                        ('recall', train_metrics['recall_per_class']),
                        ('specificity', train_metrics['specificity_per_class']),
                        ('f1', train_metrics['f1_per_class']),
                        ('classification_dice', train_metrics['classification_dice_per_class']),
                    ):
                        if values[grade] is not None:
                            logger.add_scalar(f'training/grade_{grade}/{metric_name}', values[grade], epoch)

        if wandb_run is not None and is_main:
            wandb_metrics = {
                'epoch': epoch,
                'train/loss': float(avg_loss),
                'train/cross_entropy_loss': float(avg_CE_loss),
                'train/accuracy': float(avg_acc),
                'train/learning_rate': float(curr_lr),
                'train/l1_regularization': float(avg_sparse_penalty),
            }
            if cfg.data.binary:
                wandb_metrics.update({
                    'train/auc': float(t_auc),
                    'train/auprc': float(t_auprc),
                })
            else:
                if train_metrics['qwk'] is not None:
                    wandb_metrics['train/qwk'] = float(train_metrics['qwk'])
                wandb_metrics['train/bin_accuracy'] = float(avg_bin_acc)
                if train_map_stats is not None:
                    wandb_metrics['train/maps_mean_abs'] = train_map_stats['mean_abs']
                    wandb_metrics['train/maps_fraction_positive'] = train_map_stats['frac_positive']
                if val_metrics.get('activation_map_stats') is not None:
                    wandb_metrics['validation/maps_mean_abs'] = val_metrics['activation_map_stats']['mean_abs']
                    wandb_metrics['validation/maps_fraction_positive'] = val_metrics['activation_map_stats']['frac_positive']
                for scope, metrics in (('train', train_metrics), ('validation', val_metrics)):
                    for metric_name in (
                        'qwk', 'kappa', 'accuracy', 'accuracy_macro', 'auc_macro',
                        'classification_dice_macro', 'precision_macro', 'precision_weighted',
                        'recall_macro', 'recall_weighted', 'specificity_macro', 'f1_macro', 'f1_weighted',
                    ):
                        metric_value = metrics.get(metric_name)
                        if metric_value is not None:
                            wandb_metrics[f'{scope}/{metric_name}'] = metric_value
                    for grade in range(cfg.data.num_classes):
                        for metric_name, values in (
                            ('auc', metrics['auc_per_class']),
                            ('accuracy', metrics['accuracy_per_class']),
                            ('precision', metrics['precision_per_class']),
                            ('recall', metrics['recall_per_class']),
                            ('specificity', metrics['specificity_per_class']),
                            ('f1', metrics['f1_per_class']),
                            ('classification_dice', metrics['classification_dice_per_class']),
                        ):
                            if values[grade] is not None:
                                wandb_metrics[f'{scope}/grade_{grade}/{metric_name}'] = values[grade]
                        wandb_metrics[f'{scope}/support_grade_{grade}'] = metrics['support_per_class'][grade]
                        wandb_metrics[f'{scope}/predicted_grade_{grade}'] = metrics['predicted_count_per_class'][grade]
            if epoch % cfg.train.eval_interval == 0:
                wandb_metrics.update({
                    'validation/loss': float(loss_),
                    'validation/accuracy': float(acc),
                })
                if cfg.data.binary:
                    wandb_metrics.update({
                        'validation/auc': float(v_auc),
                        'validation/auprc': float(v_auprc),
                    })
                else:
                    wandb_run.summary['best_validation_qwk'] = float(kappa_indicator)
                    import wandb
                    table = wandb.Table(
                        columns=['true\\pred'] + [str(i) for i in range(cfg.data.num_classes)]
                    )
                    for grade, row in enumerate(val_metrics['confusion_matrix']):
                        table.add_data(str(grade), *row)
                    wandb_metrics['validation/confusion_matrix'] = table
            wandb_run.log(wandb_metrics, step=epoch)

        epoch_seconds = time.time() - epoch_start
        if is_main and not cfg.data.binary:
            _print_epoch_summary(
                epoch, cfg.train.epochs, epoch_seconds, curr_lr,
                train_metrics, val_metrics, avg_loss, avg_CE_loss,
                avg_sparse_penalty, loss_, avg_bin_acc, train_map_stats,
                val_metrics.get('activation_map_stats'),
            )

            # Keep the epoch-level numeric report and confusion matrix with the run.
            epoch_record = {
                'epoch': epoch,
                'epoch_time_s': epoch_seconds,
                'learning_rate': float(curr_lr),
                'train_loss': float(avg_loss),
                'train_cross_entropy_loss': float(avg_CE_loss),
                'train_sparsity_penalty': float(avg_sparse_penalty),
                'validation_loss': float(loss_),
                'train_binary_accuracy_grade_ge_threshold': float(avg_bin_acc),
                'validation_binary_accuracy_grade_ge_threshold': float(bin_acc),
            }
            if train_map_stats is not None:
                epoch_record['train_maps_mean_abs'] = train_map_stats['mean_abs']
                epoch_record['train_maps_fraction_positive'] = train_map_stats['frac_positive']
            if val_metrics.get('activation_map_stats') is not None:
                epoch_record['validation_maps_mean_abs'] = val_metrics['activation_map_stats']['mean_abs']
                epoch_record['validation_maps_fraction_positive'] = val_metrics['activation_map_stats']['frac_positive']
            for split, metrics in (('train', train_metrics), ('validation', val_metrics)):
                for name in (
                    'qwk', 'kappa', 'accuracy', 'accuracy_macro', 'auc_macro',
                    'classification_dice_macro', 'precision_macro', 'precision_weighted',
                    'recall_macro', 'recall_weighted', 'specificity_macro', 'f1_macro', 'f1_weighted',
                ):
                    epoch_record[f'{split}_{name}'] = metrics[name]
                for name in (
                    'auc_per_class', 'accuracy_per_class', 'classification_dice_per_class',
                    'precision_per_class', 'recall_per_class', 'specificity_per_class',
                    'f1_per_class', 'support_per_class', 'predicted_count_per_class',
                ):
                    for grade, value in enumerate(metrics[name]):
                        epoch_record[f'{split}_{name.removesuffix("_per_class")}_grade_{grade}'] = value
            for true_grade, row in enumerate(val_metrics['confusion_matrix']):
                for predicted_grade, count in enumerate(row):
                    epoch_record[f'val_cm_true_{true_grade}_pred_{predicted_grade}'] = count
            epoch_records.append(epoch_record)
            pd.DataFrame(epoch_records).to_csv(
                os.path.join(save_path, 'summarize.csv'), index=False
            )
            with open(os.path.join(save_path, 'epoch_metrics.jsonl'), 'a', encoding='utf-8') as handle:
                handle.write(json.dumps({
                    'epoch': epoch,
                    'epoch_time_s': epoch_seconds,
                    'learning_rate': float(curr_lr),
                    'train_loss': float(avg_loss),
                    'validation_loss': float(loss_),
                    'train': train_metrics,
                    'validation': val_metrics,
                }, allow_nan=False) + '\n')

            figure_dir = os.path.join(os.path.dirname(save_path), 'figures')
            os.makedirs(figure_dir, exist_ok=True)
            matrix = np.asarray(val_metrics['confusion_matrix'])
            fig, ax = plt.subplots(figsize=(6, 5))
            image = ax.imshow(matrix, cmap='Blues')
            ax.set(
                xlabel='Predicted grade', ylabel='True grade',
                xticks=np.arange(cfg.data.num_classes), yticks=np.arange(cfg.data.num_classes),
                title=f'APTOS validation confusion matrix (epoch {epoch})',
            )
            for row_index in range(matrix.shape[0]):
                for col_index in range(matrix.shape[1]):
                    ax.text(col_index, row_index, str(matrix[row_index, col_index]),
                            ha='center', va='center')
            fig.colorbar(image, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(figure_dir, f'validation_confusion_matrix_epoch_{epoch:02d}.png'), dpi=150)
            if logger:
                logger.add_figure('validation/confusion_matrix', fig, epoch)
            plt.close(fig)

        if distributed:
            dist.barrier()

            #logger.flush()

        train_loss.append(avg_loss); train_acc.append(avg_acc); 
        lr.append(curr_lr)
        e_CE_loss.append(avg_CE_loss); e_reg.append(avg_act_map); e_l1_reg.append(avg_epoch_l1_reg)

    # save final model
    if is_main:
        save_weights(model, os.path.join(save_path, 'final_weights.pt'))
    #save_weights(best_model, os.path.join(cfg.base.save_path, 'final_best_weights.pt'))
    if logger:
        logger.close()   

    mess = 'best validation \n acc= {} \n bin acc. = {} \n auc= {} \n spec= {}, sens= {}, prec= {}, loss= {}'
    print(mess.format(max_indicator, bin_indicator, max_auc, max_spe, max_sens, max_pre, min_loss_indicator)) 

def evaluate(cfg, model, checkpoint, test_dataset, estimator, type_ds):
    weights = torch.load(checkpoint, map_location='cpu')
    loss = nn.CrossEntropyLoss()
    
    if isinstance(model, (torch.nn.DataParallel, DistributedDataParallel)):
        model.module.load_state_dict(weights, strict=True)
    else:
        model.load_state_dict(weights, strict=True)
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(getattr(cfg.train, 'micro_batch_size', cfg.train.batch_size)),
        num_workers=cfg.train.num_workers,
        shuffle=False,
        pin_memory=cfg.train.pin_memory
    )

    print(f'Running on {type_ds} set...')
    eval(cfg, model, test_loader, estimator, loss_func=loss)

    #print('========================================')
    if cfg.data.binary:
        list_auc, list_auprc, list_others = estimator.get_auc_auprc(5)
        auc = list_auc[0]
        auprc, sens, prec, spec = list_auprc[0], list_others[0], list_others[1], list_others[2]

        print('Finished! {} acc {}'.format(type_ds, estimator.get_accuracy(6)[0]))
        print('loss:', estimator.get_val_loss())
        print('AUC: {}, sens: {}, spec: {}, prec: {}, AUPRC: {}'.format(auc, sens, spec, prec, auprc))
        print('Confusion Matrix:')
        print(estimator.conf_mat)   
    else:
        metrics = classification_metrics_from_estimator(estimator, cfg.data.num_classes)
        metrics['macro_auc'] = metrics['auc_macro']
        metrics['loss'] = float(estimator.get_val_loss(6))
        metrics['activation_map_stats'] = getattr(estimator, 'activation_map_stats', None)
        metrics['binary_accuracy_grade_ge_threshold'] = float(estimator.get_accuracy()[1])
        print(
            '{} metrics: QWK={}; Acc={}; macro Dice/F1={}; macro AUC={}; Kappa={}'.format(
                type_ds,
                _metric_text(metrics['qwk'], 6),
                _metric_text(metrics['accuracy'], 6),
                _metric_text(metrics['classification_dice_macro'], 6),
                _metric_text(metrics['auc_macro'], 6),
                _metric_text(metrics['kappa'], 6),
            )
        )
        print('Confusion matrix (rows = true grade, columns = predicted grade):')
        for row in metrics['confusion_matrix']:
            print('  ' + ' '.join(f'{value:5d}' for value in row))
        return metrics
    #print('========================================')


def eval(cfg, model, dataloader, estimator, loss_func=None):
    model.eval()
    device = cfg.base.device
    criterion = cfg.train.criterion
    torch.set_grad_enabled(False)
    l = {}
    if loss_func:
        loss_function = loss_func       
        l['op'] = lambda tensor: tensor.item()
    else:
        loss_function = lambda a,b: 1
        l['op'] = lambda a: 0

    estimator.reset()
    epoch_loss, avg_val_loss = 0, 0
    activation_abs_total = activation_positive_total = activation_sample_count = 0.0
    for step, test_data in enumerate(dataloader):
        X, y = test_data
        X, y = X.to(device), y.to(device)
        y = select_target_type(y, criterion)
        #print('y value......: ', y)

        y_pred = model(X)
        if cfg.train.sparsity and 'avgpool' in activation:
            feature_maps = activation['avgpool'].detach().float()
            batch_count = X.size(0)
            activation_abs_total += feature_maps.abs().mean().item() * batch_count
            activation_positive_total += (feature_maps > 0).float().mean().item() * batch_count
            activation_sample_count += batch_count
        '''
        if y.shape[0] == 1:
            y_pred = y_pred.view(-1)
            print('shape 1 prediction shape: ', y_pred.shape)
        '''
        estimator.update(y_pred, y)

        #print('loss: ', loss_func)
        #print('prediction shape: ', y_pred.shape)
        #print('y shape: ', y.shape)
        #print('y shape: ', y.shape[0])

        loss = loss_function(y_pred, y)
        #print('loss: ', loss)
        epoch_loss += l['op'](loss) #loss.item()
        avg_val_loss = epoch_loss / (step + 1)

    #print('valllllllllll')
    #exit()

    if loss_func:
        #print('loss function yes: ', loss_func)
        estimator.update_val_loss(avg_val_loss)
    #else:
    #    print('no loss ', loss_func)

    estimator.activation_map_stats = (
        {
            'mean_abs': activation_abs_total / activation_sample_count,
            'frac_positive': activation_positive_total / activation_sample_count,
        }
        if activation_sample_count else None
    )
    model.train()
    torch.set_grad_enabled(True)


# define weighted_sampler
def initialize_sampler(cfg, train_dataset):
    sampling_strategy = cfg.data.sampling_strategy
    if sampling_strategy == 'class_balanced':
        weighted_sampler = ScheduledWeightedSampler(train_dataset, 1)
    elif sampling_strategy == 'progressively_balanced':
        weighted_sampler = ScheduledWeightedSampler(train_dataset, cfg.data.sampling_weights_decay_rate)
    else:
        weighted_sampler = None
    return weighted_sampler


# define data loader
def initialize_dataloader(cfg, train_dataset, val_dataset, weighted_sampler):
    batch_size = int(getattr(cfg.train, 'micro_batch_size', cfg.train.batch_size))
    num_workers = cfg.train.num_workers
    pin_memory = cfg.train.pin_memory
    distributed_sampler = None
    if dist.is_available() and dist.is_initialized():
        if weighted_sampler is not None:
            raise ValueError('Distributed sparse-activation training currently requires instance_balanced sampling.')
        distributed_sampler = DistributedSampler(
            train_dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=True,
            seed=int(cfg.base.random_seed),
            drop_last=False,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(weighted_sampler is None and distributed_sampler is None),
        sampler=distributed_sampler if distributed_sampler is not None else weighted_sampler,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=pin_memory
    )

    return train_loader, val_loader


# define loss and loss weights scheduler
def initialize_loss(cfg, train_dataset):
    criterion = cfg.train.criterion
    criterion_args = cfg.criterion_args[criterion]

    weight = None
    loss_weight_scheduler = None
    loss_weight = cfg.train.loss_weight
    if criterion == 'cross_entropy':
        if loss_weight == 'balance':
            loss_weight_scheduler = LossWeightsScheduler(train_dataset, 1)
        elif loss_weight == 'dynamic':
            loss_weight_scheduler = LossWeightsScheduler(train_dataset, cfg.train.loss_weight_decay_rate)
        elif isinstance(loss_weight, list):
            assert len(loss_weight) == len(train_dataset.classes)
            weight = torch.as_tensor(loss_weight, dtype=torch.float32, device=cfg.base.device)
        loss = nn.CrossEntropyLoss(weight=weight, **criterion_args)
    elif criterion == 'mean_square_error':
        loss = nn.MSELoss(**criterion_args)
    elif criterion == 'mean_absolute_error':
        loss = nn.L1Loss(**criterion_args)
    elif criterion == 'smooth_L1':
        loss = nn.SmoothL1Loss(**criterion_args)
    elif criterion == 'kappa_loss':
        loss = KappaLoss(**criterion_args)
    elif criterion == 'focal_loss':
        loss = FocalLoss(**criterion_args)
    else:
        raise NotImplementedError('Not implemented loss function.')

    loss_function = WarpedLoss(loss, criterion)
    return loss_function, loss_weight_scheduler


# define optmizer
def initialize_optimizer(cfg, model):
    optimizer_strategy = cfg.solver.optimizer
    learning_rate = cfg.solver.learning_rate
    weight_decay = cfg.solver.weight_decay
    momentum = cfg.solver.momentum
    nesterov = cfg.solver.nesterov
    if optimizer_strategy == 'SGD':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay
        )
    elif optimizer_strategy == 'ADAM':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:
        raise NotImplementedError('Not implemented optimizer.')

    return optimizer


# define learning rate scheduler
def initialize_lr_scheduler(cfg, optimizer):
    warmup_epochs = cfg.train.warmup_epochs
    learning_rate = cfg.solver.learning_rate
    scheduler_strategy = cfg.solver.lr_scheduler

    if not scheduler_strategy:
        lr_scheduler = None
    else:
        scheduler_args = cfg.scheduler_args[scheduler_strategy]
        if scheduler_strategy == 'cosine':
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **scheduler_args)
        elif scheduler_strategy == 'multiple_steps':
            lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **scheduler_args)
        elif scheduler_strategy == 'reduce_on_plateau':
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_args)
        elif scheduler_strategy == 'exponential':
            lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, **scheduler_args)
        elif scheduler_strategy == 'clipped_cosine':
            lr_scheduler = ClippedCosineAnnealingLR(optimizer, **scheduler_args)
        else:
            raise NotImplementedError('Not implemented learning rate scheduler.')

    if warmup_epochs > 0:
        warmup_scheduler = WarmupLRScheduler(optimizer, warmup_epochs, learning_rate)
    else:
        warmup_scheduler = None

    return lr_scheduler, warmup_scheduler
