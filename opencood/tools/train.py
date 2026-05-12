# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>
# License: TDG-Attribution-NonCommercial-NoDistrib


import argparse
import os
import statistics

import torch
import torch.nn as nn
import tqdm
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader, DistributedSampler

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.tools import multi_gpu_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils


def train_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", type=str, required=True,
                        help='data generation yaml file needed ')
    parser.add_argument('--model_dir', default='',
                        help='Continued training path')
    parser.add_argument("--half", action='store_true',
                        help="whether train with half precision.")
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    opt = parser.parse_args()
    return opt


def is_jscc_name(name):
    return (
        'fusion_net.jscc' in name or
        'fusion_net.encoder' in name or
        'fusion_net.decoder' in name
    )


def freeze_bn_except_jscc(model):
    for name, module in model.named_modules():
        if not is_jscc_name(name) and isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.eval()


def pcgrad_safe_grads(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(param) if grad is None else grad for grad, param in zip(grads, params)]


def pcgrad_dot(grads_a, grads_b):
    dot = None
    for grad_a, grad_b in zip(grads_a, grads_b):
        value = torch.sum(grad_a * grad_b)
        dot = value if dot is None else dot + value
    return dot


def pcgrad_project(source_grads, target_grads, eps=1e-12):
    dot = pcgrad_dot(source_grads, target_grads)
    target_norm_sq = pcgrad_dot(target_grads, target_grads)
    if dot is not None and dot.item() < 0 and target_norm_sq.item() > eps:
        coeff = dot / (target_norm_sq + eps)
        return [src - coeff * tgt for src, tgt in zip(source_grads, target_grads)]
    return source_grads


def assign_grads(params, grads):
    for param, grad in zip(params, grads):
        if param.grad is None:
            param.grad = grad.detach().clone()
        else:
            param.grad.copy_(grad.detach())


def resolve_forward_snr(hypes, is_train=True):
    train_params = hypes['train_params']
    if is_train:
        sampling = train_params.get('train_snr_sampling', {})
        if sampling.get('enabled', False):
            values = sampling.get('values', [])
            weights = sampling.get('weights', None)
            if not values:
                raise ValueError('train_snr_sampling.values must not be empty')
            if weights is None:
                weights = [1.0] * len(values)
            if len(weights) != len(values):
                raise ValueError('train_snr_sampling.weights must match values')
            weight_tensor = torch.tensor(weights, dtype=torch.float32)
            sampled_idx = torch.multinomial(weight_tensor, 1).item()
            return float(values[sampled_idx])

        train_snr = train_params.get('train_snr', None)
        return None if train_snr is None else float(train_snr)

    eval_snr = train_params.get('eval_snr', None)
    if eval_snr is not None:
        return float(eval_snr)
    train_snr = train_params.get('train_snr', None)
    return None if train_snr is None else float(train_snr)


def forward_with_optional_snr(model, batch_data, hypes, snr=None):
    if snr is None:
        return model(batch_data['ego'])
    return model(batch_data['ego'], snr=float(snr))


def describe_train_snr(hypes):
    train_snr = hypes['train_params'].get('train_snr', None)
    eval_snr = hypes['train_params'].get('eval_snr', None)
    sampling = hypes['train_params'].get('train_snr_sampling', {})
    if sampling.get('enabled', False):
        return (
            'mixed sampling values=%s weights=%s eval_snr=%s' %
            (sampling.get('values'), sampling.get('weights'), eval_snr)
        )
    return train_snr if train_snr is not None else 'default model snr'


def backward_decoder_head_pcgrad(loss_dict, pcgrad_params, lambda_det, lambda_mse):
    decoder_params = pcgrad_params['decoder']
    cls_params = pcgrad_params['cls_head']
    reg_params = pcgrad_params['reg_head']

    conf_loss = loss_dict['conf_loss']
    reg_loss = loss_dict['reg_loss']
    mse_loss = loss_dict['mse_loss']

    conf_dec_grads = pcgrad_safe_grads(lambda_det * conf_loss, decoder_params)
    reg_dec_grads = pcgrad_safe_grads(lambda_det * reg_loss, decoder_params)
    mse_dec_grads = pcgrad_safe_grads(lambda_mse * mse_loss, decoder_params)

    # Detection-protected PCGrad: only project MSE away from detection gradients.
    mse_dec_grads = pcgrad_project(mse_dec_grads, reg_dec_grads)
    mse_dec_grads = pcgrad_project(mse_dec_grads, conf_dec_grads)
    decoder_grads = [g_conf + g_reg + g_mse for g_conf, g_reg, g_mse in
                     zip(conf_dec_grads, reg_dec_grads, mse_dec_grads)]
    assign_grads(decoder_params, decoder_grads)

    if cls_params:
        cls_grads = pcgrad_safe_grads(lambda_det * conf_loss, cls_params)
        assign_grads(cls_params, cls_grads)
    if reg_params:
        reg_grads = pcgrad_safe_grads(lambda_det * reg_loss, reg_params)
        assign_grads(reg_params, reg_grads)


def backward_jscc_pcgrad(loss_dict, jscc_params, lambda_det, lambda_mse):
    """MSE-protected PCGrad for JSCC-only fine-tuning.

    Detection gradients are useful only if they do not fight the feature
    reconstruction objective, so conflicting conf/reg components are projected
    away from the MSE gradient before the final JSCC update is assigned.
    """
    conf_loss = loss_dict['conf_loss']
    reg_loss = loss_dict['reg_loss']
    mse_loss = loss_dict['mse_loss']

    mse_grads = pcgrad_safe_grads(lambda_mse * mse_loss, jscc_params)
    conf_grads = pcgrad_safe_grads(lambda_det * conf_loss, jscc_params)
    reg_grads = pcgrad_safe_grads(lambda_det * reg_loss, jscc_params)

    conf_grads = pcgrad_project(conf_grads, mse_grads)
    reg_grads = pcgrad_project(reg_grads, mse_grads)
    jscc_grads = [g_mse + g_conf + g_reg for g_mse, g_conf, g_reg in
                  zip(mse_grads, conf_grads, reg_grads)]
    assign_grads(jscc_params, jscc_grads)


def main():
    opt = train_parser()
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)
    print('USING YAML:', opt.hypes_yaml)
    print('stage1_pretrain_comm =', hypes['train_params'].get('stage1_pretrain_comm'))
    print('mse_pretrain_only =', hypes['loss']['args'].get('mse_pretrain_only'))
    print('lambda_det =', hypes['loss']['args'].get('lambda_det'))
    print('lambda_mse =', hypes['loss']['args'].get('lambda_mse'))
    '''
    hypes['train_params']['stage1_pretrain_comm'] = True
    hypes['train_params']['epoches'] = 10
    hypes['loss']['args']['lambda_det'] = 0.8
    hypes['loss']['args']['lambda_mse'] = 0.2
    hypes['loss']['args']['mse_pretrain_only'] = False
    '''

    multi_gpu_utils.init_distributed_mode(opt)

    print('-----------------Dataset Building------------------')
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes, visualize=False, train=False)

    num_workers = hypes['train_params'].get('num_workers', 2)
    pin_memory = bool(hypes['train_params'].get('pin_memory', False))
    persistent_workers = bool(
        hypes['train_params'].get('persistent_workers', num_workers > 0)
    ) if num_workers > 0 else False
    prefetch_factor = int(hypes['train_params'].get('prefetch_factor', 2))
    print('num_workers =', num_workers)
    print('pin_memory =', pin_memory)
    print('persistent_workers =', persistent_workers)
    print('prefetch_factor =', prefetch_factor if num_workers > 0 else 'n/a')

    dataloader_kwargs = {
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    if num_workers > 0:
        dataloader_kwargs['persistent_workers'] = persistent_workers
        dataloader_kwargs['prefetch_factor'] = prefetch_factor

    if opt.distributed:
        sampler_train = DistributedSampler(opencood_train_dataset)
        sampler_val = DistributedSampler(opencood_validate_dataset,
                                         shuffle=False)

        batch_sampler_train = torch.utils.data.BatchSampler(
            sampler_train, hypes['train_params']['batch_size'], drop_last=True)

        train_loader = DataLoader(opencood_train_dataset,
                                  batch_sampler=batch_sampler_train,
                                  collate_fn=opencood_train_dataset.collate_batch_train,
                                  **dataloader_kwargs)
        val_loader = DataLoader(opencood_validate_dataset,
                                sampler=sampler_val,
                                collate_fn=opencood_train_dataset.collate_batch_train,
                                drop_last=False,
                                **dataloader_kwargs)
    else:
        train_loader = DataLoader(opencood_train_dataset,
                                  batch_size=hypes['train_params']['batch_size'],
                                  collate_fn=opencood_train_dataset.collate_batch_train,
                                  shuffle=True,
                                  drop_last=True,
                                  **dataloader_kwargs)
        val_loader = DataLoader(opencood_validate_dataset,
                                batch_size=hypes['train_params']['batch_size'],
                                collate_fn=opencood_train_dataset.collate_batch_train,
                                shuffle=False,
                                drop_last=True,
                                **dataloader_kwargs)

    print('---------------Creating Model------------------')
    model = train_utils.create_model(hypes)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # if we want to train from last checkpoint.
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(saved_path,
                                                         model)

    else:
        init_epoch = 0
        # if we train the model from scratch, we need to create a folder
        # to save the model,
        saved_path = train_utils.setup_train(hypes)
    train_mode = hypes['train_params'].get('train_mode', None)

    if train_mode is None:
        if hypes['train_params'].get('stage1_pretrain_comm', False):
            train_mode = 'comm_only'
        else:
            train_mode = 'all'

    print('train_mode =', train_mode)

    if train_mode == 'comm_only':
        for name, param in model.named_parameters():
            param.requires_grad = is_jscc_name(name)
        print('Mode: only JSCC encoder/decoder are trainable')

    elif train_mode == 'jscc_fusion_head':
        for name, param in model.named_parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            if (
                'fusion_net.encoder' in name or
                'fusion_net.decoder' in name or
                'fusion_net' in name or
                'cls_head' in name or
                'reg_head' in name
            ):
                param.requires_grad = True

        print('Mode: JSCC + fusion_net + cls_head + reg_head are trainable')

    elif train_mode == 'jscc_head':
        for name, param in model.named_parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            if (
                'fusion_net.jscc' in name or
                'cls_head' in name or
                'reg_head' in name
            ):
                param.requires_grad = True

        print('Mode: only JSCC + cls_head + reg_head are trainable')

    elif train_mode == 'decoder_head':
        for name, param in model.named_parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            if (
                'fusion_net.jscc.decoder' in name or
                'cls_head' in name or
                'reg_head' in name
            ):
                param.requires_grad = True

        print('Mode: only JSCC decoder + cls_head + reg_head are trainable')

    elif train_mode == 'decoder_head_pcgrad':
        for name, param in model.named_parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            if (
                'fusion_net.jscc.decoder' in name or
                'cls_head' in name or
                'reg_head' in name
            ):
                param.requires_grad = True

        print('Mode: JSCC decoder + cls_head + reg_head with detection-protected PCGrad')

    elif train_mode == 'jscc_pcgrad':
        for name, param in model.named_parameters():
            param.requires_grad = is_jscc_name(name)

        print('Mode: JSCC encoder/decoder with MSE-protected PCGrad')

    elif train_mode == 'head_only':
        for name, param in model.named_parameters():
            param.requires_grad = False

        for name, param in model.named_parameters():
            if (
                'cls_head' in name or
                'reg_head' in name
            ):
                param.requires_grad = True

        print('Mode: only cls_head + reg_head are trainable')

    elif train_mode == 'all':
        for name, param in model.named_parameters():
            param.requires_grad = True
        print('Mode: all parameters are trainable')

    else:
        raise ValueError(f'Unknown train_mode: {train_mode}')

    trainable_count = 0
    trainable_param_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_count += 1
            trainable_param_count += param.numel()
            print('trainable:', name)
    print('trainable tensors =', trainable_count)
    print('trainable parameters =', trainable_param_count)
    if trainable_count == 0:
        raise RuntimeError('No trainable parameters. Please check train_mode and freeze rules.')
    # we assume gpu is necessary
    if torch.cuda.is_available():
        model.to(device)
    model_without_ddp = model

    if opt.distributed:
        model = \
            torch.nn.parallel.DistributedDataParallel(model,
                                                      device_ids=[opt.gpu],
                                                      find_unused_parameters=True)
        model_without_ddp = model.module

    # define the loss
    criterion = train_utils.create_loss(hypes)

    # optimizer setup
    optimizer = train_utils.setup_optimizer(hypes, model_without_ddp)
    # lr scheduler setup
    num_steps = len(train_loader)
    scheduler = train_utils.setup_lr_schedular(hypes, optimizer, num_steps)

    # record training
    writer = SummaryWriter(saved_path)

    # half precision training
    if opt.half:
        scaler = torch.cuda.amp.GradScaler()

    pcgrad_params = None
    if train_mode == 'decoder_head_pcgrad':
        if opt.half:
            raise NotImplementedError('decoder_head_pcgrad does not support --half yet.')
        pcgrad_params = {
            'decoder': [param for name, param in model_without_ddp.named_parameters()
                        if param.requires_grad and 'fusion_net.jscc.decoder' in name],
            'cls_head': [param for name, param in model_without_ddp.named_parameters()
                         if param.requires_grad and 'cls_head' in name],
            'reg_head': [param for name, param in model_without_ddp.named_parameters()
                         if param.requires_grad and 'reg_head' in name],
        }
        print('pcgrad decoder params =', sum(param.numel() for param in pcgrad_params['decoder']))
        print('pcgrad cls_head params =', sum(param.numel() for param in pcgrad_params['cls_head']))
        print('pcgrad reg_head params =', sum(param.numel() for param in pcgrad_params['reg_head']))
    elif train_mode == 'jscc_pcgrad':
        if opt.half:
            raise NotImplementedError('jscc_pcgrad does not support --half yet.')
        pcgrad_params = {
            'jscc': [param for name, param in model_without_ddp.named_parameters()
                     if param.requires_grad and is_jscc_name(name)]
        }
        print('pcgrad jscc params =', sum(param.numel() for param in pcgrad_params['jscc']))

    print('train_snr =', describe_train_snr(hypes))

    print('Training start')
    epoches = hypes['train_params']['epoches']

    for epoch in range(init_epoch, max(epoches, init_epoch)):
        if hypes['lr_scheduler']['core_method'] != 'cosineannealwarm':
            scheduler.step(epoch)
        if hypes['lr_scheduler']['core_method'] == 'cosineannealwarm':
            scheduler.step_update(epoch * num_steps + 0)

        for param_group in optimizer.param_groups:
            print('learning rate %.7f' % param_group["lr"])

        if opt.distributed:
            sampler_train.set_epoch(epoch)

        pbar2 = tqdm.tqdm(total=len(train_loader), leave=True)

        for i, batch_data in enumerate(train_loader):
            model.train()
            freeze_bn_except_jscc(model)
            model.zero_grad()
            optimizer.zero_grad()

            batch_data = train_utils.to_device(batch_data, device)

            forward_snr = resolve_forward_snr(hypes, is_train=True)
            sampling = hypes['train_params'].get('train_snr_sampling', {})
            if sampling.get('enabled', False):
                log_snr_freq = int(hypes['train_params'].get('log_snr_freq', 20))
                if i % max(log_snr_freq, 1) == 0:
                    print('[epoch %d][%d/%d], sampled_snr = %.2f dB' %
                          (epoch, i + 1, len(train_loader), forward_snr))

            if not opt.half:
                ouput_dict = forward_with_optional_snr(
                    model, batch_data, hypes, snr=forward_snr)
                final_loss = criterion(ouput_dict,
                                       batch_data['ego']['label_dict'])
            else:
                with torch.cuda.amp.autocast():
                    ouput_dict = forward_with_optional_snr(
                        model, batch_data, hypes, snr=forward_snr)
                    final_loss = criterion(ouput_dict,
                                           batch_data['ego']['label_dict'])

            criterion.logging(epoch, i, len(train_loader), writer, pbar=pbar2)
            pbar2.update(1)

            if not final_loss.requires_grad:
                continue

            if train_mode == 'decoder_head_pcgrad':
                backward_decoder_head_pcgrad(criterion.loss_dict,
                                             pcgrad_params,
                                             hypes['loss']['args'].get('lambda_det', 1.0),
                                             hypes['loss']['args'].get('lambda_mse', 1.0))
                torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=5.0)
                optimizer.step()
            elif train_mode == 'jscc_pcgrad':
                backward_jscc_pcgrad(criterion.loss_dict,
                                     pcgrad_params['jscc'],
                                     hypes['loss']['args'].get('lambda_det', 1.0),
                                     hypes['loss']['args'].get('lambda_mse', 1.0))
                torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=5.0)
                optimizer.step()
            elif not opt.half:
                final_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            else:
                scaler.scale(final_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()

            if hypes['lr_scheduler']['core_method'] == 'cosineannealwarm':
                scheduler.step_update(epoch * num_steps + i)

        if epoch % hypes['train_params']['save_freq'] == 0:
            os.makedirs(saved_path, exist_ok=True)
            torch.save(model_without_ddp.state_dict(),
                       os.path.join(saved_path, 'net_epoch%d.pth' % (epoch + 1)))

        if epoch % hypes['train_params']['eval_freq'] == 0:
            valid_ave_loss = []

            with torch.no_grad():
                for i, batch_data in enumerate(val_loader):
                    model.eval()

                    batch_data = train_utils.to_device(batch_data, device)
                    forward_snr = resolve_forward_snr(hypes, is_train=False)
                    ouput_dict = forward_with_optional_snr(
                        model, batch_data, hypes, snr=forward_snr)

                    final_loss = criterion(ouput_dict,
                                           batch_data['ego']['label_dict'])
                    valid_ave_loss.append(final_loss.item())

            valid_ave_loss = statistics.mean(valid_ave_loss)
            print('At epoch %d, the validation loss is %f' % (epoch, valid_ave_loss))
            writer.add_scalar('Validate_Loss', valid_ave_loss, epoch)

    print('Training Finished, checkpoints saved to %s' % saved_path)


if __name__ == '__main__':
    main()
