import argparse

import json
import sys
import os

parser = argparse.ArgumentParser(description='Pruning Script')
parser.add_argument('--model', choices=['resnet50', 'vgg11', 'resnet18', 'swinv2t', 'vit_b', 'convnext_b', 'convnext_t', 'lenet', 'bert', 'minilm'], default='lenet', help='Select the model (resnet50, resnet18, vgg11, swinv2t, vit_b, convnext_t, lenet, bert, minilm)')
parser.add_argument('--starting_model', help='The path for the initial model weights')
parser.add_argument('--algorithm', choices=['genetic', 'pso', 'aiwpso', 'cpso', 'clpso', 'htvacpso', 'ldwpso', 'ppso', 'random', 'uniform', 'grid', 'greedy', 'monotone'], default='genetic', help='Select the pruning algorithm')
parser.add_argument('--loss_type', choices=['acc', 'custom', 'custom2', 'custom3', 'customf', 'custom2f', 'custom3f', 'weighted'], default='acc', help='Select the loss type (acc, custom)')
parser.add_argument('--dataset', choices=['imagenet', 'mnist', 'cifar10', 'cifar100', 'flowers', 'catsanddogs', 'agnews'], default='mnist', help='Select the dataset (imagenet, mnist, cifar10, cifar100, agnews)')
parser.add_argument('--no_cuda', action='store_true', help='Don\'t use se cuda if available')
parser.add_argument('--min_svd', type=float, default=None, help='Only accept models with at least this ratio of SVD reduction')
parser.add_argument('--min_prune', type=float, default=None, help='Only accept models with at least this ratio of pruning reduction')
parser.add_argument('--min_flops', type=float, default=None, help='Only accept models with at least this ratio of flops reduction')
parser.add_argument('--num_generations', type=int, default=20, help='Number of generations to prune')
parser.add_argument('--population_size', type=int, default=40, help='Number of individuals per generation')
parser.add_argument('--output_directory', default='./outputs', help='The directory where to put the results')
parser.add_argument('--modify_resnet', action='store_true', help='Modify ResNet models (stride=1 for the first convolution and skip the first maxpool) for better results with small images')
parser.add_argument('--train_lr', default=4e-4, type=float, help='The learning rate used for fine-tuning the network')
parser.add_argument('--suffix', default=None, type=str, help='Suffix of the file in the output')
parser.add_argument('--slimming_type', choices=['hybrid', 'prune', 'svd'], default='hybrid', help='Type of slimming algorithm to use')
parser.add_argument('train_data_path')
parser.add_argument('test_data_path')

args = parser.parse_args()

name = f'{args.model}_{args.dataset}_{args.algorithm}_{args.loss_type}_{args.min_svd}_{args.min_prune}_{args.min_flops}_{args.slimming_type}'

if args.suffix is not None:
    name = name + '_' + args.suffix

file = os.path.join(args.output_directory, f'{name}.json')

if os.path.isfile(file):
    print(f'File "{file}" already exists', file=sys.stderr)
    exit(1)

import torch
import torchvision
from torchvision import transforms

from prune import *
from extra.train_lenet import LeNet

algorithms = {
        'genetic': genetic_prune,
        'pso': pso_prune,
        'aiwpso': aiwpso_prune,
        'ldwpso': ldwpso_prune,
        'cpso': cpso_prune,
        'clpso': clpso_prune,
        'htvacpso': htvacpso_prune,
        'ppso': ppso_prune,
        'random': random_search_prune,
        'uniform': uniform_prune,
        'grid': grid_scan_prune,
        'greedy': greedy_prune,
        'monotone': monotone_prune
        }

device = torch.device('cuda' if not args.no_cuda and torch.cuda.is_available() else 'cpu')
layers = [torch.nn.Conv2d]

# Set the default minimum pruning ratio
min_svd = args.min_svd
min_prune = args.min_prune
min_flops = args.min_flops

num_classes = 1000
initial_mean = [.5]
initial_std = [.25]

# Create dataset based on the selected dataset
if args.dataset == 'imagenet':
    transform = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.transforms()
    trainset = torchvision.datasets.ImageFolder(root=args.train_data_path, transform=transform)
    testset = torchvision.datasets.ImageFolder(root=args.test_data_path, transform=transform)
    initial_mean = [.20, .40, .60, .80]
    initial_std = [.3, .3, .3, .3]
elif args.dataset == 'mnist':
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    trainset = torchvision.datasets.MNIST(root=args.train_data_path, train=True, download=True, transform=transform)
    testset = torchvision.datasets.MNIST(root=args.test_data_path, train=False, download=True, transform=transform)
    num_classes = 10
elif args.dataset == 'cifar10':
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    trainset = torchvision.datasets.CIFAR10(root=args.train_data_path, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root=args.test_data_path, train=False, download=True, transform=transform)
    num_classes = 10
elif args.dataset == 'cifar100':
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    trainset = torchvision.datasets.CIFAR100(root=args.train_data_path, train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR100(root=args.test_data_path, train=False, download=True, transform=transform)
    num_classes = 100
elif args.dataset == 'flowers':
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    trainset = torchvision.datasets.Flowers102(args.train_data_path, split='train', transform=transform)
    testset = torchvision.datasets.Flowers102(args.test_data_path, split='val', transform=transform)
    num_classes = 102
elif args.dataset == 'catsanddogs':
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = torchvision.datasets.ImageFolder(args.train_data_path, transform=transform)
    # Split dataset into train and test sets
    train_size = int(0.75 * len(dataset))
    test_size = len(dataset) - train_size
    trainset, testset = torch.utils.data.random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    num_classes = 2
elif args.dataset == 'agnews':
    from datasets import load_dataset
    from transformers import BertTokenizer
    dataset = load_dataset('ag_news')

    # Load the tokenizer and model
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    # Tokenize the input (truncation and padding)
    def tokenize_function(examples):
            return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
    num_classes = 4
    trainset = tokenized_datasets['train']
    testset = tokenized_datasets['test']
    initial_mean = [.40, .50, .60, .70]
    initial_std = [.3, .3, .3, .3]

trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=12)
testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=12)


# Create the model based on the selected model architecture
if args.model == 'resnet50':
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if num_classes==1000 else None
    model = torchvision.models.resnet50(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'resnet18':
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.resnet18(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'vgg11':
    weights = torchvision.models.VGG11_BN_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.vgg11_bn(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'vgg18':
    weights = torchvision.models.VGG19_BN_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.vgg19_bn(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'swinv2t':
    weights = torchvision.models.Swin_V2_T_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.swin_v2_t(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'vit_b':
    weights = torchvision.models.ViT_B_32_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.vit_b_32(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'convnext_t':
    weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.convnext_tiny(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'convnext_b':
    weights = torchvision.models.ConvNeXt_Base_Weights.IMAGENET1K_V1 if num_classes==1000 else None
    model = torchvision.models.convnext_base(
            weights=weights,
            num_classes=num_classes
            )
elif args.model == 'lenet':
    assert args.starting_model is not None, "Starting model must be specified for LeNet"
    model = LeNet(num_classes)
    layers = [torch.nn.Conv2d, torch.nn.Linear]
elif args.model == 'bert':
    from transformers import BertForSequenceClassification
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_classes)
    layers = [torch.nn.Linear]
elif args.model == 'minilm':
    from transformers import BertForSequenceClassification
    model = BertForSequenceClassification.from_pretrained('microsoft/MiniLM-L12-H384-uncased', num_labels=num_classes)
    layers = [torch.nn.Linear]

if args.modify_resnet:
    assert args.model.startswith('resnet'), 'Can only modify ResNet if working with ResNet'
    model.conv1 = torch.nn.Conv2d(3, model.conv1.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = torch.nn.Identity()

if args.starting_model is not None:
    # Load the starting model state
    model.load_state_dict(torch.load(args.starting_model, map_location='cpu'))

model = model.to(device)

pargs = [model, testloader, trainloader, device, args.num_generations, args.population_size, min_svd, min_prune, min_flops]
kwargs = {'layers': layers, 'learning_rate': args.train_lr, 'loss_type': args.loss_type, 'initial_mean': initial_mean, 'initial_std': initial_std, 'slimming_type': args.slimming_type}

# Pruning algorithm selection
solution = algorithms[args.algorithm](*pargs, **kwargs)

solution['slimming_type'] = args.slimming_type

# Save the solution to a JSON file
with open(file, 'w') as f:
    json.dump(solution, f)

