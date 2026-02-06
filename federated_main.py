#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6


import os
import copy
import time
import pickle
import numpy as np
from tqdm import tqdm

import torch
from tensorboardX import SummaryWriter

from options import args_parser
from update import *
from models import *
from utils import *


if __name__ == '__main__':
    start_time = time.time()

    # define paths
    path_project = os.path.abspath('..')
    logger = SummaryWriter('../logs')

    args = args_parser()
    exp_details(args)

    if args.gpu:
        torch.cuda.set_device(args.gpu_id)
    device = 'cuda' if args.gpu else 'cpu'


    # load dataset and user groups
    train_dataset, test_dataset, user_groups = get_dataset(args)



    # BUILD MODEL
    if args.model == 'cnn':
        # Convolutional neural netork
        if args.dataset == 'mnist':
            global_model = CNNMnist(args=args)
        elif args.dataset == 'fmnist':
            global_model = CNNFashion_Mnist(args=args)
        elif args.dataset == 'cifar':
            global_model = CNNCifar(args=args)

    elif args.model == 'mlp':
        # Multi-layer preceptron
        img_size = train_dataset[0][0].shape
        len_in = 1
        for x in img_size:
            len_in *= x
            global_model = MLP(dim_in=len_in, dim_hidden=64,
                               dim_out=args.num_classes)
    elif args.model == 'sae':
        hidden_dims = [256, 128, 64]  # 应该是一个包含隐藏层维度的列表或元组
        global_model = StackedAutoencoderWithDynamicAttention(input_dim=784, hidden_dims=hidden_dims, num_classes=args.num_classes)

    else:
        exit('Error: unrecognized model')

    # Set the model to train and send it to device.
    global_model = global_model.to(device)
    global_model.train()
    print(global_model)

    # copy weights
    global_weights = global_model.state_dict()

    # Training
    train_loss, train_accuracy = [], []
    val_acc_list, net_list = [], []
    cv_loss, cv_acc = [], []
    print_every = 2
    val_loss_pre, counter = 0, 0

    for epoch in tqdm(range(args.epochs)):
        local_weights, local_losses = [], []
        teachers_outputs = []
        print(f'\n | Global Training Round : {epoch+1} |\n')

        global_model.train()
        m = max(int(args.frac * args.num_users), 1)
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)

        # 确保用户索引不会超出数据集大小
        num_samples_per_user = len(train_dataset) // args.num_users

        # 打印调试信息，检查user_groups的生成
        print(f"Total number of samples: {len(train_dataset)}")
        print(f"Number of users: {args.num_users}, Samples per user: {num_samples_per_user}")

        user_groups = {}
        for i in range(args.num_users):
            # 分配样本索引给用户，确保索引不超出数据集大小
            user_groups[i] = np.random.choice(range(len(train_dataset)), num_samples_per_user, replace=False)

        # 用于存储所有教师模型的输出
        teacher_outputs = []

        # 遍历每个用户（本地客户端），计算本地模型作为教师的输出
        for idx in idxs_users:
            # 更新本地模型
            local_model = LocalUpdate(args=args, dataset=train_dataset, idxs=user_groups[idx], logger=logger)
            w, loss = local_model.update_weights(model=copy.deepcopy(global_model), global_round=epoch)

            # 保存本地模型的权重和损失
            local_weights.append(copy.deepcopy(w))
            local_losses.append(copy.deepcopy(loss))

            # 加载本地模型权重，作为教师模型
            teacher_model = copy.deepcopy(global_model)
            teacher_model.load_state_dict(w)
            teacher_model = teacher_model.to(device)

            # 将模型设置为评估模式
            teacher_model.eval()

            # 存储输出
            all_outputs = []
            all_labels = []  # 如果需要标签

            # 使用 DataLoader 遍历数据集
            # 使用 DataLoader 遍历数据集
            train_loader = DataLoader(train_dataset, batch_size=100, shuffle=False)

            with torch.no_grad():  # 不需要计算梯度
                for images, labels in train_loader:
                    images = images.to(device)  # 将数据移到合适的设备 (CPU 或 GPU)
                    labels = labels.to(device)  # 如果需要标签用于后续操作

                    # 获取模型输出
                    outputs = teacher_model(images)

                    # 收集输出
                    all_outputs.append(outputs.cpu())  # 移回 CPU
                    all_labels.append(labels.cpu())  # 收集标签（可选）

        # 将输出拼接成一个张量
        all_outputs = torch.cat(all_outputs, dim=0)
        all_labels = torch.cat(all_labels, dim=0)  # 拼接标签，如果需要

        # 存储当前教师模型的输出
        teacher_outputs.append(all_outputs)

        # 现在 teacher_outputs 包含了所有教师模型的输出
        learningrate = args.lr
        # 通过聚合教师模型的输出来更新全局模型
        global_model = aggregate_teachers_to_student(
            teachers_outputs=all_outputs,
            global_model=global_model,
            train_loader=train_loader,
            device=device,
            T=1.0,
            alpha=0.6,
            args=args
        )

        # 使用更新后的全局模型作为教师模型，进行知识蒸馏
        for distillation_epoch in range(1):
        # 使用当前全局模型的输出作为教师输出
            with torch.no_grad():
                all_outputs = []
                for inputs, _ in train_loader:
                    inputs = inputs.to(device)
                    outputs = global_model(inputs)
                    all_outputs.append(outputs.cpu())
                all_outputs = torch.cat(all_outputs, dim=0)

            # 进行迭代知识蒸馏
            global_model = distillation_teachers_to_student(
                teachers_outputs=all_outputs,
                global_model=global_model,
                train_loader=train_loader,
                device=device,
                T=0.5,
                alpha=0.1,
                args=args
            )

        # update global weights
        global_model.load_state_dict(global_weights)



        loss_avg = sum(local_losses) / len(local_losses)
        train_loss.append(loss_avg)

    # Calculate avg training accuracy over all users at every epoch
    list_acc, list_loss = [], []
    global_model.eval()
    for c in range(args.num_users):
        local_model = LocalUpdate(args=args, dataset=train_dataset,
                                    idxs=user_groups[idx], logger=logger)
        acc, loss = local_model.inference(model=global_model)
        list_acc.append(acc)
        list_loss.append(loss)
    train_accuracy.append(sum(list_acc)/len(list_acc))

    # print global training loss after every 'i' rounds
    if (epoch+1) % print_every == 0:
        print(f' \nAvg Training Stats after {epoch+1} global rounds:')
        print(f'Training Loss : {np.mean(np.array(train_loss))}')
        print('Train Accuracy: {:.2f}% \n'.format(100*train_accuracy[-1]))

    # Test inference after completion of training
    test_acc, test_loss = test_inference(args, global_model, test_dataset)

    print(f' \n Results after {args.epochs} global rounds of training:')
    print("|---- Avg Train Accuracy: {:.2f}%".format(100*train_accuracy[-1]))
    print("|---- Test Accuracy: {:.2f}%".format(100*test_acc))

    # Saving the objects train_loss and train_accuracy:
    file_name = '../save/objects/{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}].pkl'.\
        format(args.dataset, args.model, args.epochs, args.frac, args.iid,
               args.local_ep, args.local_bs)

    with open(file_name, 'wb') as f:
        pickle.dump([train_loss, train_accuracy], f)

    print('\n Total Run Time: {0:0.4f}'.format(time.time()-start_time))

    test_labels, test_preds = test_inference_and_save_labels(args, global_model, test_dataset,
                                                             filename='test_predictions.txt')


    # PLOTTING (optional)
    # import matplotlib
    # import matplotlib.pyplot as plt
    # matplotlib.use('Agg')

    # Plot Loss curve
    # plt.figure()
    # plt.title('Training Loss vs Communication rounds')
    # plt.plot(range(len(train_loss)), train_loss, color='r')
    # plt.ylabel('Training loss')
    # plt.xlabel('Communication Rounds')
    # plt.savefig('../save/fed_{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}]_loss.png'.
    #             format(args.dataset, args.model, args.epochs, args.frac,
    #                    args.iid, args.local_ep, args.local_bs))
    #
    # # Plot Average Accuracy vs Communication rounds
    # plt.figure()
    # plt.title('Average Accuracy vs Communication rounds')
    # plt.plot(range(len(train_accuracy)), train_accuracy, color='k')
    # plt.ylabel('Average Accuracy')
    # plt.xlabel('Communication Rounds')
    # plt.savefig('../save/fed_{}_{}_{}_C[{}]_iid[{}]_E[{}]_B[{}]_acc.png'.
    #             format(args.dataset, args.model, args.epochs, args.frac,
    #                    args.iid, args.local_ep, args.local_bs))
