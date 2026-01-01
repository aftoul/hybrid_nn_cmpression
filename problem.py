import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from extra.utils import evaluate

from mealpy import FloatVar, Problem

from copy import deepcopy
from typing import Optional, Union, Tuple
import torch_flops

def get_target_modules(model, layer_classes = None):
    if layer_classes is None:
        layer_classes = (nn.Linear, nn.Conv2d)
    target_modules = []
    sel, uel = 0, 0
    for name, module in model.named_modules():
        if isinstance(module, layer_classes):
            target_modules.append(name)

    return target_modules

def create_pruned_model(model, pruning_amounts, parameter_names, target_params):
    pruned_model = deepcopy(model)
    pruned_model.load_state_dict(model.state_dict())
    for name, amount in zip(target_params, pruning_amounts):
        module = pruned_model.get_submodule(name)
        if isinstance(module, nn.Sequential):
            mods = list(module)
        else:
            mods = [module]
        parameters = [(m, n) for m in mods for n in parameter_names]
        prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=amount)
    return pruned_model

def decompose_matrix(mat, amount):
    s1, s2 = mat.shape
    U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
    Ss = S.sqrt().diag()
    U, Vh = U@Ss, Ss@Vh
    d = max(math.ceil(((1 - amount) * s1 * s2) / (s1 + s2)), 1)
    if s1 * d + d * s2 >= s1 * s2:
        return None
    Uk, Vhk = U[:, :d], Vh[:d, :]
    return Uk, Vhk

def decompose_conv2d(module, amount):
    if module.groups != 1:
        return module
    weight = module.weight
    o, i, kh, kw = weight.shape
    weight = weight.permute(1, 2, 0, 3)
    weight = weight.reshape(i*kh, o*kw)
    result = decompose_matrix(weight, amount)
    if result is None:
        return module
    w1, w2 = result
    w1 = w1.reshape(i, kh, 1, -1).permute(3, 0, 1, 2)
    w2 = w2.reshape(-1, o, 1, kw).permute(1, 0, 2, 3)
    conv1 = nn.Conv2d(
            i, w1.shape[0], (kh, 1), stride=(module.stride[0], 1),
            padding=(module.padding[0], 0), dilation=(module.dilation[0], 1),
            padding_mode=module.padding_mode, bias = False
            )
    conv2 = nn.Conv2d(
            w2.shape[1], o, (1, kw), stride=(1, module.stride[1]),
            padding=(0, module.padding[1]), dilation=(1, module.dilation[1]),
            padding_mode=module.padding_mode, bias = module.bias is not None
            )
    conv1.weight.data.copy_(w1)
    conv2.weight.data.copy_(w2)
    if module.bias is not None:
        conv2.bias.data.copy_(module.bias)
    return nn.Sequential(
            conv1,
            conv2
            )

def decompose_linear(module, amount):
    weight = module.weight
    result = decompose_matrix(weight, amount)
    if result is None:
        return module
    w2, w1 = result
    lin1 = nn.Linear(w1.shape[1], w1.shape[0], False)
    lin2 = nn.Linear(w2.shape[1], w2.shape[0], module.bias is not None)
    lin1.weight.data.copy_(w1)
    lin2.weight.data.copy_(w2)
    if module.bias is not None:
        lin2.bias.data.copy_(module.bias)
    return nn.Sequential(
            lin1,
            lin2
            )

def create_decomposed_model(model, pruning_amounts, target_modules):
    decomposed_model = deepcopy(model)
    decomposed_model.load_state_dict(model.state_dict())
    for name, amount in zip(target_modules, pruning_amounts):
        if amount == 0.:
            continue
        module = decomposed_model.get_submodule(name)
        if isinstance(module, nn.Conv2d):
            new_module = decompose_conv2d(module, amount)
        elif isinstance(module, nn.Linear):
            new_module = decompose_linear(module, amount)
        if '.' not in name:
            mod_name = name
            parent = decomposed_model
        else:
            parent_name, mod_name = name.rsplit('.', 1)
            parent = decomposed_model.get_submodule(parent_name)

        setattr(parent, mod_name, new_module)

    return decomposed_model


def get_pruned_fraction(model, pruning_amounts, parameter_names, target_modules):
    total = sum(p.numel() for p in model.parameters())
    pruned = 0
    for name, amount in zip(target_modules, pruning_amounts):
        module = model.get_submodule(name)
        for nm, p in module.named_parameters():
            if not nm.endswith(tuple(parameter_names)):
                continue
            pruned += int(p.numel() * amount)
    return pruned / total


def get_pruned_params(model, pruning_amounts, parameter_names, target_modules):
    total = sum(p.numel() for p in model.parameters())
    pruned = 0
    for name, amount in zip(target_modules, pruning_amounts):
        module = model.get_submodule(name)
        for nm, p in module.named_parameters():
            if not nm.endswith(tuple(parameter_names)):
                continue
            pruned += int(p.numel() * amount)
    return pruned

def get_flops(model, example):
    flops_counter = torch_flops.TorchFLOPsByFX(model)
    flops_counter.propagate(example)
    total_flops = flops_counter.print_total_flops(show=False)
    return total_flops

def get_pruned_flops(model, example, target_modules):
    copy_pruned_model = deepcopy(model)
    for m in target_modules:
        mod = copy_pruned_model.get_submodule(m)
        if not isinstance(mod, nn.Sequential):
            mod = [mod]
        for m in mod:
            prune.remove(m, 'weight')
    copy_pruned_model = copy_pruned_model
    return get_flops(copy_pruned_model, example)


def fitness_function(model, solution, testloader, target_modules, loss_type='acc', min_prune=None, min_svd=None, min_flops=None, parameter_names=None, device='cpu', fn='simple', weight=0.5, running=True):
    if not running:
        return [0.]
    original_model = model
    with torch.no_grad():
        if fn == 'hybrid' or fn == 'svd':
            new_model = create_decomposed_model(model, solution[:len(target_modules)], target_modules)
            total_params = 0
            reduced_params = 0
            for name in target_modules:
                total_params += model.get_submodule(name).weight.numel()
                new_module = new_model.get_submodule(name)
                if isinstance(new_module, nn.Sequential):
                    reduced_params += new_module[0].weight.numel() + new_module[1].weight.numel()
                else:
                    reduced_params += new_module.weight.numel()
            dec_frac = 1 - (reduced_params / total_params)
            model = new_model
            model.to(device)
        else:
            dec_frac = 1.
        if fn == 'hybrid' or fn == 'prune':
            if fn == 'hybrid':
                psol = solution[len(target_modules):]
            else:
                psol = solution
            pfrac = get_pruned_fraction(model, psol, parameter_names, target_modules)
            pruned_model = create_pruned_model(model, psol, parameter_names, target_modules)
            original_model.to(device).eval()
            pruned_model.to(device).eval()
            model = pruned_model
        else:
            pfrac = 1.
        batch = next(iter(testloader))
        if isinstance(batch, dict):
            example = batch['input_ids'][0][None].to(device)
        else:
            example = batch[0][0][None].to(device)
        original_flops = get_flops(original_model, example)
        if fn in ('prune', 'hybrid'):
            flops = get_pruned_flops(model, example, target_modules)
        else:
            flops = get_flops(model, example)
        flop_ratio = 1 - flops/original_flops
        if (min_svd is None or dec_frac >= min_svd) and (min_prune is None or pfrac >= min_prune) and (min_flops is None or flop_ratio >= min_flops):
            model.eval()
            accuracy = evaluate(model, testloader, device, verbose=False)
        else:
            return [min(pfrac - (min_prune or 0.0), dec_frac - (min_svd or 0.0), flop_ratio - (min_flops or 0.0))]
    if fn != 'hybrid':
        if fn == 'prune':
            frac = pfrac
        else:
            frac = dec_frac
        if loss_type=='acc':
            return [accuracy]
        if loss_type=='custom':
            return [accuracy / (2 - frac)]
        if loss_type=='custom2':
            return [accuracy / ((2 - frac)**2)]
        if loss_type=='custom3':
            return [accuracy / ((2 - frac)**3)]
        if loss_type=='weighted':
            return [.25*accuracy + .75*frac]
    else:
        if loss_type=='customf':
            return [accuracy / (2 - flop_ratio)]
        if loss_type=='custom2f':
            return [accuracy / ((2 - flop_ratio)**2)]
        if loss_type=='custom3f':
            return [accuracy / ((2 - flop_ratio)**3)]
        if loss_type=='custom':
            return [accuracy / (2 - (pfrac*.25 + dec_frac*.75))]
        if loss_type=='custom2':
            return [accuracy / ((2 - (pfrac*.25 + dec_frac*.75))**2)]
        if loss_type=='custom3':
            return [accuracy / ((2 - (pfrac*.25 + dec_frac*.75))**3)]

class PruningProblem(Problem):
    def __init__(
            self, model, testloader,
            layer_classes = None,
            parameter_names = None,
            multi_objective = False,
            loss_type = 'acc',
            slimming_type = 'hybrid',
            slimming_weight = .75,
            min_svd = None,
            min_prune = None,
            min_flops = None,
            device = 'cpu',
            name = None,
            initial_mean=.5,
            initial_std=.25
            ):
        self.model = model
        self.layer_classes = layer_classes if layer_classes is not None else [nn.Linear, nn.Conv2d]
        self.parameter_names = parameter_names if parameter_names is not None else ['weight']
        self.multi_objective = multi_objective
        self.loss_type = loss_type
        self.testloader = testloader

        self.target_modules = get_target_modules(model)
        for t in self.target_modules:
            if 'qkv' in t:
                self.target_modules.remove(t)
                self.target_modules.remove(t.replace('qkv', 'proj'))
        for t in self.target_modules:
            if 'out_proj' in t:
                self.target_modules.remove(t)
        self.min_prune = min_prune
        self.min_svd = min_svd
        self.min_flops = min_flops
        self.device = device
        self.slimming_type = slimming_type
        self.slimming_weight = slimming_weight
        self.running = False
        self.dim = 0
        if slimming_type == 'prune' or slimming_type == 'hybrid':
            self.dim += len(self.target_modules) * len(self.parameter_names)
        if slimming_type == 'svd' or slimming_type == 'hybrid':
            self.dim += len(self.target_modules)
        super().__init__(
                FloatVar(lb=[0.]*self.dim, ub=[.90]*self.dim),
                'max'
                )
        self.name = name or "Neural Net Pruning Problem"
        self.save_population = True
        self.initial_mean = initial_mean
        self.initial_std = initial_std

    def obj_func(self, x):
        obj = fitness_function(
                self.model, x, self.testloader,
                self.target_modules,
                loss_type=self.loss_type,
                min_svd=self.min_svd,
                min_prune=self.min_prune,
                min_flops=self.min_flops,
                parameter_names=self.parameter_names,
                device=self.device,
                fn = self.slimming_type,
                weight = self.slimming_weight,
                running = self.running
                )
        return obj

    def initial_population(self, num_sol):
        a = num_sol
        pops = []
        for i, (mean, std) in enumerate(zip(self.initial_mean, self.initial_std)):
            n = math.ceil(a / len(self.initial_mean))
            if i == len(self.initial_mean) - 1:
                n = min(n, a - n*(len(self.initial_mean)-1))
            pop = np.random.normal(mean, std, size=(n, self.dim))
            pops.append(pop)
        pop = np.concatenate(pops, 0)
        pop = np.clip(pop, 0., .80)
        return pop
    
    def get_pruned_model(self, x):
        return create_pruned_model(self.model, x, self.parameter_names, self.target_modules)
