import json
import glob
import os
import random

import torch
from torch import nn, optim
import torchvision
from torchvision import transforms

import torch_flops
import numpy as np

from extra.utils import train, evaluate
from problem import (
        get_target_modules,
        create_pruned_model,
        create_decomposed_model,
        get_pruned_fraction,
        get_pruned_params,
        get_flops,
        get_pruned_flops,
        )


seed = 42

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ============================================================
# Config
# ============================================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

INPUT_DIR = sys.argv[1]
OUTPUT_DIR = sys.argv[2]

train_data_path = sys.argv[3]
test_data_path = sys.argv[3]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Core logic
# ============================================================
def solve(
    file,
    base_model,
    testloader,
    trainloader,
    device,
    criterion=None,
    learning_rate=4e-4,
    finetune_epochs=5,
):
    # --------------------------------------------------------
    # Load pruning result
    # --------------------------------------------------------
    with open(file) as f:
        answer = json.load(f)

    slimming_type = 'hybrid'
    if 'slimming_type' in answer:
        slimming_type = answer['slimming_type']
    print(slimming_type)

    champion = answer["champion"]

    target_modules = get_target_modules(base_model)
    parameter_names = ["weight"]

    # --------------------------------------------------------
    # FLOPs before pruning
    # --------------------------------------------------------
    batch, _ = next(iter(trainloader))
    example = batch[0][None].to(device)

    orig_flops = get_flops(base_model, example)
    orig_params = sum(p.numel() for p in base_model.parameters())

    # --------------------------------------------------------
    # Stage 1: structured decomposition
    # --------------------------------------------------------
    if slimming_type in ('svd', 'hybrid'):
        new_model = create_decomposed_model(
            base_model,
            champion[:len(target_modules)],
            target_modules
        )
    else:
        new_model = model

    stage_params = sum((p != 0.).sum().item() for p in new_model.parameters())

    # --------------------------------------------------------
    # Stage 2: unstructured pruning
    # --------------------------------------------------------
    if slimming_type in ('prune', 'hybrid'):
        if slimming_type == 'hybrid':
            sol = champion[len(target_modules):]
        else:
            sol = champion
        params = stage_params - get_pruned_params(
            new_model,
            sol,
            parameter_names,
            target_modules
        )
        pruned_model = create_pruned_model(
            new_model,
            sol,
            parameter_names,
            target_modules
        ).to(device)
    else:
        params = stage_params
        pruned_model = new_model.to(device)

    # --------------------------------------------------------
    # Accuracy BEFORE fine-tuning
    # --------------------------------------------------------
    pruned_accuracy = evaluate(
        pruned_model,
        testloader,
        device,
        verbose=False
    )

    # --------------------------------------------------------
    # Fine-tuning
    # --------------------------------------------------------
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        pruned_model.parameters(),
        lr=learning_rate
    )

    train(
        pruned_model,
        trainloader,
        testloader,
        criterion,
        optimizer,
        device,
        epochs=finetune_epochs
    )

    finetuned_accuracy = evaluate(
        pruned_model,
        testloader,
        device,
        verbose=False
    )
    # --------------------------------------------------------
    # FLOPs AFTER slimming
    # --------------------------------------------------------
    if slimming_type in ('prune', 'hybrid'):
        flops = get_pruned_flops(
            pruned_model,
            example,
            target_modules
        )
    else:
        flops = get_flops(
            pruned_model,
            example
        )

    # --------------------------------------------------------
    # Output structure (unchanged)
    # --------------------------------------------------------
    return {
        "slimming_type": slimming_type,
        "best_individuals": answer.get("best_individuals"),
        "champion": champion,
        "accuracy_pruned": pruned_accuracy,
        "accuracy_finetuned": finetuned_accuracy,
        "flops": flops,
        "s1_params": stage_params,
        "params": params,
        "flops_ratio": flops / orig_flops,
        "param_ratio": params / orig_params,
    }


# ============================================================
# Dataset
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

trainset = torchvision.datasets.CIFAR10(
    root=train_data_path,
    train=True,
    download=True,
    transform=transform
)

testset = torchvision.datasets.CIFAR10(
    root=test_data_path,
    train=False,
    download=True,
    transform=transform
)

trainloader = torch.utils.data.DataLoader(
    trainset, batch_size=128, shuffle=True, num_workers=4
)

testloader = torch.utils.data.DataLoader(
    testset, batch_size=256, shuffle=False, num_workers=4
)

# ============================================================
# Model
# ============================================================

num_classes = 10

model = torchvision.models.resnet18(
    weights=None,
    num_classes=num_classes
)

model.conv1 = nn.Conv2d(
    model.conv1.in_channels,
    model.conv1.out_channels,
    kernel_size=3,
    padding=1,
    bias=False
)
model.maxpool = nn.Identity()

model.load_state_dict(
    torch.load('models/resnet18_cifar10.pth', map_location='cpu')
)

model = model.to(device)
model.eval()

# ============================================================
# Batch processing
# ============================================================

for file in glob.glob(os.path.join(INPUT_DIR, '*cifar10*.json')):
    print(f'Processing {file}')
    result = solve(
        file,
        model,
        testloader,
        trainloader,
        device
    )

    out_path = os.path.join(
        OUTPUT_DIR,
        os.path.basename(file)
    )

    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)

