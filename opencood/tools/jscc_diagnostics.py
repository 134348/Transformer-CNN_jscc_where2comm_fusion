import argparse
import json
import math
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.data_utils.datasets import build_dataset
from opencood.tools import train_utils


def parse_args():
    parser = argparse.ArgumentParser(
        description='Diagnose Transformer JSCC feature distortion and loss-gradient conflicts.'
    )
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--validate_dir', default='/home/admin2409/OPV2V/test_culver_city')
    parser.add_argument('--output', default='')
    parser.add_argument('--snr', type=float, default=10.0)
    parser.add_argument('--cr', type=float, default=0.005)
    parser.add_argument('--communication_threshold', type=float, default=0.15)
    parser.add_argument('--score_threshold', type=float, default=0.27)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_batches', type=int, default=8)
    parser.add_argument('--seed', type=int, default=2026)
    return parser.parse_args()


def replace_host_paths(hypes):
    for key in ('root_dir', 'validate_dir'):
        value = hypes.get(key)
        if isinstance(value, str) and value.startswith('/home/llgroup-cp/OPV2V'):
            hypes[key] = value.replace('/home/llgroup-cp/OPV2V', '/home/admin2409/OPV2V', 1)


def configure_hypes(hypes, args):
    replace_host_paths(hypes)
    hypes['validate_dir'] = args.validate_dir
    hypes['comm_scene_filter'] = {
        'enabled': True,
        'min_valid_cavs': 2,
        'max_kept_cavs': 2,
    }

    fusion_args = hypes['model']['args']['where2comm_fusion']
    fusion_args['enforce_two_cavs'] = True
    fusion_args['perfect_transmission'] = False
    fusion_args['communication']['cr'] = args.cr
    fusion_args['communication']['threshold'] = args.communication_threshold

    hypes['postprocess']['target_args']['score_threshold'] = args.score_threshold
    hypes.setdefault('train_params', {})['batch_size'] = args.batch_size
    hypes['train_params']['num_workers'] = 0
    hypes['train_params']['pin_memory'] = False
    hypes['train_params']['persistent_workers'] = False
    hypes['train_params']['train_snr'] = args.snr
    hypes['loss']['args']['mse_pretrain_only'] = False
    hypes['loss']['args']['lambda_det'] = 1.0
    hypes['loss']['args']['lambda_mse'] = 1.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_jscc_name(name):
    return 'fusion_net.jscc' in name


def vectorize_grads(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    flat = []
    for grad, param in zip(grads, params):
        if grad is None:
            flat.append(torch.zeros(param.numel(), device=param.device, dtype=param.dtype))
        else:
            flat.append(grad.reshape(-1))
    if not flat:
        return None
    return torch.cat(flat)


def cosine_value(a, b):
    if a is None or b is None:
        return None
    denom = a.norm() * b.norm()
    if denom.item() <= 1e-12:
        return None
    return torch.dot(a, b) / denom


def project_grad(source, target, eps=1e-12):
    dot = torch.dot(source, target)
    target_norm_sq = torch.dot(target, target)
    if dot.item() < 0 and target_norm_sq.item() > eps:
        return source - dot / (target_norm_sq + eps) * target
    return source


def update_scalar(stats, key, value):
    if value is None:
        return
    stats[key].append(float(value))


def summarize_values(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'count': int(arr.size),
    }


def summarize_cosines(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        'mean': float(arr.mean()),
        'std': float(arr.std()),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'count': int(arr.size),
        'negative_ratio': float((arr < 0).mean()),
    }


def module_param_groups(model):
    groups = {
        'jscc.encoder': [],
        'jscc.decoder': [],
        'encoder.conv': [],
        'decoder.output_layer': [],
    }
    for name, param in model.named_parameters():
        if 'fusion_net.jscc.encoder.' in name:
            groups['jscc.encoder'].append(param)
        if 'fusion_net.jscc.decoder.' in name:
            groups['jscc.decoder'].append(param)
        if 'fusion_net.jscc.encoder.conv.' in name:
            groups['encoder.conv'].append(param)
        if 'fusion_net.jscc.decoder.output_layer.' in name:
            groups['decoder.output_layer'].append(param)
    return groups


def add_activation_hooks(model, activation_stats):
    handles = []
    modules = {
        'encoder': model.fusion_net.jscc.encoder,
        'encoder.conv': model.fusion_net.jscc.encoder.conv,
        'decoder': model.fusion_net.jscc.decoder,
        'decoder.output_layer': model.fusion_net.jscc.decoder.output_layer,
    }

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor = output.detach()
            activation_stats[name]['norm'].append(float(tensor.norm()))
            activation_stats[name]['mean_abs'].append(float(tensor.abs().mean()))
            activation_stats[name]['std'].append(float(tensor.float().std()))
            activation_stats[name]['shape'] = list(tensor.shape)
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_hook(make_hook(name)))
    return handles


def main():
    args = parse_args()
    set_seed(args.seed)

    opt = argparse.Namespace(model_dir=args.model_dir)
    hypes = yaml_utils.load_yaml(None, opt)
    configure_hypes(hypes, args)

    dataset = build_dataset(hypes, visualize=False, train=False)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=0,
        collate_fn=dataset.collate_batch_train,
        shuffle=False,
        drop_last=True,
        pin_memory=False,
    )

    model = train_utils.create_model(hypes)
    _, model = train_utils.load_saved_model(args.model_dir, model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    for _, param in model.named_parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if is_jscc_name(name):
            param.requires_grad = True

    criterion = train_utils.create_loss(hypes)
    param_groups = module_param_groups(model)
    activation_stats = defaultdict(lambda: defaultdict(list))
    handles = add_activation_hooks(model, activation_stats)

    feature_stats = defaultdict(list)
    loss_stats = defaultdict(list)
    grad_norm_stats = defaultdict(list)
    grad_cos_stats = defaultdict(list)
    pcgrad_stats = defaultdict(list)
    record_lens = []

    processed_batches = 0
    for batch_id, batch_data in enumerate(loader):
        if batch_id >= args.num_batches:
            break

        batch_data = train_utils.to_device(batch_data, device)
        record_len = batch_data['ego']['record_len'].detach().cpu().tolist()
        record_lens.append(record_len)
        if any(item != 2 for item in record_len):
            raise AssertionError(f'Expected all record_len to equal 2, got {record_len}')

        model.zero_grad(set_to_none=True)
        output_dict = model(batch_data['ego'], snr=args.snr)
        _ = criterion(output_dict, batch_data['ego']['label_dict'])
        loss_dict = criterion.loss_dict

        before = output_dict.get('feat_before_channel')
        after = output_dict.get('feat_after_channel')
        if before is not None and after is not None:
            before_flat = before.reshape(-1)
            after_flat = after.reshape(-1)
            update_scalar(feature_stats, 'mse', F.mse_loss(after, before).detach())
            update_scalar(feature_stats, 'cosine', cosine_value(after_flat.detach(), before_flat.detach()))
            before_norm = before_flat.norm().item()
            if before_norm > 1e-12:
                update_scalar(feature_stats, 'norm_ratio', after_flat.norm().detach() / before_flat.norm().detach())
            update_scalar(feature_stats, 'before_norm', before_flat.norm().detach())
            update_scalar(feature_stats, 'after_norm', after_flat.norm().detach())

        for key in ('total_loss', 'mse_loss', 'conf_loss', 'reg_loss', 'det_loss'):
            update_scalar(loss_stats, key, loss_dict[key].detach())

        for module_name, params in param_groups.items():
            grads = {
                'mse': vectorize_grads(loss_dict['mse_loss'], params),
                'conf': vectorize_grads(loss_dict['conf_loss'], params),
                'reg': vectorize_grads(loss_dict['reg_loss'], params),
            }
            for loss_name, grad in grads.items():
                if grad is not None:
                    update_scalar(grad_norm_stats, f'{module_name}.{loss_name}', grad.norm().detach())

            for left, right in (('mse', 'conf'), ('mse', 'reg'), ('conf', 'reg')):
                cos = cosine_value(grads[left], grads[right])
                update_scalar(grad_cos_stats, f'{module_name}.{left}_vs_{right}', cos)

            if grads['mse'] is not None and grads['conf'] is not None and grads['reg'] is not None:
                projected = project_grad(grads['mse'], grads['conf'])
                projected = project_grad(projected, grads['reg'])
                original_norm = grads['mse'].norm().item()
                if original_norm > 1e-12:
                    update_scalar(
                        pcgrad_stats,
                        f'{module_name}.mse_projected_norm_ratio',
                        projected.norm().detach() / grads['mse'].norm().detach()
                    )

        processed_batches += 1

    for handle in handles:
        handle.remove()

    result = {
        'model_dir': args.model_dir,
        'validate_dir': args.validate_dir,
        'snr': args.snr,
        'cr': args.cr,
        'communication_threshold': args.communication_threshold,
        'score_threshold': args.score_threshold,
        'batch_size': args.batch_size,
        'num_batches_requested': args.num_batches,
        'num_batches_processed': processed_batches,
        'record_lens': record_lens,
        'dataset_len': len(dataset),
        'feature': {key: summarize_values(value) for key, value in feature_stats.items()},
        'loss': {key: summarize_values(value) for key, value in loss_stats.items()},
        'grad_norm': {key: summarize_values(value) for key, value in grad_norm_stats.items()},
        'grad_cosine': {key: summarize_cosines(value) for key, value in grad_cos_stats.items()},
        'pcgrad': {key: summarize_values(value) for key, value in pcgrad_stats.items()},
        'activation': {
            name: {metric: summarize_values(values) if metric != 'shape' else values
                   for metric, values in metrics.items()}
            for name, metrics in activation_stats.items()
        },
    }

    output = args.output
    if not output:
        output = os.path.join(args.model_dir, 'jscc_diag.json')
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
