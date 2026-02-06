#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import torch
from torchvision import datasets, transforms
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal
from sampling import cifar_iid, cifar_noniid
from torch.utils.data import DataLoader, Subset, TensorDataset
import torch.nn.functional as F
from models import *



def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """

    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'
        apply_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,
                                         transform=apply_transform)

        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True,
                                        transform=apply_transform)

        # Sample training data amongst users
        if args.iid:
            # Sample IID user data from CIFAR
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from CIFAR
            if args.unequal:
                # Chose unequal splits for every user
                raise NotImplementedError()
            else:
                # Chose equal splits for every user
                user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset == 'cifar100':
        data_dir = '../data/cifar100/'
        apply_transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        train_dataset = datasets.CIFAR100(data_dir, train=True, download=True,
                                          transform=apply_transform)

        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True,
                                         transform=apply_transform)

        # Sample training data amongst users
        if args.iid:
            # Sample IID user data from CIFAR-100
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from CIFAR-100
            if args.unequal:
                # Chose unequal splits for every user
                raise NotImplementedError()
            else:
                # Chose equal splits for every user
                user_groups = cifar_noniid(train_dataset, args.num_users)

    elif args.dataset in ['mnist', 'fmnist']:
        # 设置数据目录
        data_dir = f"../data/{args.dataset}/"

        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        if args.dataset == 'mnist':
            train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                           transform=apply_transform)
            test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                          transform=apply_transform)
        else:
            train_dataset = datasets.FashionMNIST(data_dir, train=True, download=True,
                                                  transform=apply_transform)
            test_dataset = datasets.FashionMNIST(data_dir, train=False, download=True,
                                                 transform=apply_transform)

        # Sample training data amongst users
        if args.iid:
            # Sample IID user data from MNIST or FashionMNIST
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from MNIST or FashionMNIST
            if args.unequal:
                # Chose unequal splits for every user
                user_groups = mnist_noniid_unequal(train_dataset, args.num_users)
            else:
                # Chose equal splits for every user
                user_groups = mnist_noniid(train_dataset, args.num_users)

    return train_dataset, test_dataset, user_groups



def get_label_dataset(train_dataset):
    # 将数据加载到 DataLoader 中
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 选择部分已标记和未标记数据
    labeled_indices = list(range(500))  # 500个有标签样本
    unlabeled_indices = list(range(500, 60000))  # 4500个无标签样本

    labeled_data = Subset(train_dataset, labeled_indices)
    unlabeled_data = Subset(train_dataset, unlabeled_indices)

    labeled_loader = DataLoader(labeled_data, batch_size=batch_size, shuffle=True)
    unlabeled_loader = DataLoader(unlabeled_data, batch_size=batch_size, shuffle=False)

    # 获取有标签数据
    X_labeled, y_labeled = preprocess_mnist_data(labeled_loader)

    # 对标签进行OneHot编码
    y_labeled_onehot = F.one_hot(y_labeled, num_classes=10).float()

    # 初始化ELM模型
    input_dim = 28 * 28  # MNIST图片尺寸 28x28
    hidden_dim = 500  # 隐藏层节点数
    output_dim = 10  # 10个类别（数字0-9）

    elm = ELM(input_dim, hidden_dim, output_dim)

    # 训练ELM模型
    elm.fit(X_labeled, y_labeled_onehot)

    # 获取无标签数据
    X_unlabeled, _ = preprocess_mnist_data(unlabeled_loader)

    # 初始化组合数据集
    X_combined = X_labeled
    y_combined = y_labeled

    # 迭代次数
    num_iterations = 100

    # 初始阈值
    confidence_threshold = 0.9

    # 阈值调整的步长
    threshold_step = 0.02

    # 设置阈值的上下限
    min_confidence_threshold = 0.3
    max_confidence_threshold = 0.95

    # 初始化有标签数据集
    X_combined = X_labeled  # 初始有标签数据
    y_combined = y_labeled  # 初始有标签数据对应的标签

    # 初始化无标签数据集
    X_remaining = X_unlabeled

    for iteration in range(num_iterations):
        # 使用 ELM 模型对无标签数据进行预测
        with torch.no_grad():
            predictions = F.softmax(elm(X_remaining), dim=1)

        # 选择高置信度样本
        max_confidence, pseudo_labels = torch.max(predictions, dim=1)
        high_confidence_mask = max_confidence > confidence_threshold

        # 如果没有高置信度样本，降低阈值，直到达到下限
        if high_confidence_mask.sum() == 0:
            print(f"迭代 {iteration + 1}: 无高置信度样本，尝试降低阈值")
            confidence_threshold = max(min_confidence_threshold, confidence_threshold - threshold_step)
            continue

        # 获取高置信度样本及其伪标签
        X_pseudo_labeled = X_remaining[high_confidence_mask]
        y_pseudo_labeled = pseudo_labels[high_confidence_mask]

        # 将高置信度样本累加到有标签数据集中
        X_combined = torch.cat((X_combined, X_pseudo_labeled), dim=0)
        y_combined = torch.cat((y_combined, y_pseudo_labeled), dim=0)

        print(f"迭代 {iteration + 1}: 高置信度样本数: {len(X_pseudo_labeled)}")

        # 从无标签数据集中移除高置信度样本
        X_remaining = X_remaining[~high_confidence_mask]

        # 自适应调整阈值
        if len(X_pseudo_labeled) > batch_size // 2:
            # 样本数较多，提升阈值，提高选择样本的质量
            confidence_threshold = min(max_confidence_threshold, confidence_threshold + threshold_step)
        elif len(X_pseudo_labeled) < batch_size // 4:
            # 样本数较少，降低阈值，增加样本覆盖率
            confidence_threshold = max(min_confidence_threshold, confidence_threshold - threshold_step)

        # 如果剩余的无标签数据为空，结束迭代
        if len(X_remaining) == 0:
            print(f"迭代 {iteration + 1}: 无剩余的无标签样本，结束迭代")
            break

    print(f"最终用于训练的数据集样本数: {len(X_combined)}")
    X_combined_reshaped = X_combined.view(-1, 1, 28, 28)

    # 将标签也转为 Tensor，确保格式正确
    y_combined_tensor = torch.tensor(y_combined, dtype=torch.long)

    # 将数据和标签结合成一个新的 TensorDataset，保持与原始 MNIST 数据格式一致
    new_train_dataset = TensorDataset(X_combined_reshaped, y_combined_tensor)
    return new_train_dataset


def preprocess_mnist_data(loader):
    data_list, target_list = [], []
    for data, target in loader:
        data = data.view(data.size(0), -1)  # 展平 28x28 的图像为一维向量
        data_list.append(data)
        target_list.append(target)
    return torch.cat(data_list), torch.cat(target_list)

def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.epochs}\n')

    print('    Federated parameters:')
    if args.iid:
        print('    IID')
    else:
        print('    Non-IID')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.local_ep}\n')
    return


