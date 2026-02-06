#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F



class DatasetSplit(Dataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class.
    """

    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return torch.tensor(image), torch.tensor(label)


class LocalUpdate(object):
    def __init__(self, args, dataset, idxs, logger):
        self.args = args
        self.logger = logger
        self.trainloader, self.validloader, self.testloader = self.train_val_test(
            dataset, list(idxs))
        self.device = 'cuda' if args.gpu else 'cpu'
        # Default criterion set to NLL loss function
        self.criterion = nn.NLLLoss().to(self.device)

    def train_val_test(self, dataset, idxs):
        """
        Returns train, validation and test dataloaders for a given dataset
        and user indexes.
        """
        # split indexes for train, validation, and test (80, 10, 10)
        idxs_train = idxs[:int(0.8*len(idxs))]
        idxs_val = idxs[int(0.8*len(idxs)):int(0.9*len(idxs))]
        idxs_test = idxs[int(0.9*len(idxs)):]

        trainloader = DataLoader(DatasetSplit(dataset, idxs_train),
                                 batch_size=self.args.local_bs, shuffle=True)
        validloader = DataLoader(DatasetSplit(dataset, idxs_val),
                                 batch_size=int(len(idxs_val)/10), shuffle=False)
        testloader = DataLoader(DatasetSplit(dataset, idxs_test),
                                batch_size=int(len(idxs_test)/10), shuffle=False)
        return trainloader, validloader, testloader


    def update_weights(self, model, global_round):
        # Set mode to train model
        model.train()
        epoch_loss = []

        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=0.5)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr,
                                         weight_decay=1e-4)

        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels.to(self.device)

                model.zero_grad()
                outputs = model(images)
                loss = self.criterion(outputs, labels)  # 普通损失
                loss.backward()
                optimizer.step()

                if self.args.verbose and (batch_idx % 10 == 0):
                    print('| Global Round : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        global_round, iter, batch_idx * len(images),
                        len(self.trainloader.dataset),
                        100. * batch_idx / len(self.trainloader), loss.item()))
                self.logger.add_scalar('loss', loss.item())
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))

        return model.state_dict(), sum(epoch_loss) / len(epoch_loss)


    def inference(self, model):
        """ Returns the inference accuracy and loss.
        """

        model.eval()
        loss, total, correct = 0.0, 0.0, 0.0

        for batch_idx, (images, labels) in enumerate(self.testloader):
            images, labels = images.to(self.device), labels.to(self.device)

            # Inference
            outputs = model(images)
            batch_loss = self.criterion(outputs, labels)
            loss += batch_loss.item()

            # Prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        accuracy = correct/total
        return accuracy, loss


def aggregate_teachers_to_student(teachers_outputs, global_model, train_loader, device, T=5.0, alpha=0.6, args=None):
    # 获取学习率，确保 args 存在并且其中包含 lr
    if args is None or not hasattr(args, 'lr'):
        raise ValueError("args should contain 'lr' as the learning rate.")

    lr = args.lr  # 从 args 中提取学习率
    momentum = args.momentum  # 从 args 中提取动量

    global_model.train()
    global_model = global_model.to(device)
    optimizer = torch.optim.SGD(global_model.parameters(), lr=lr, momentum=momentum)

    # 每个批次训练时，获取对应的 teacher 输出
    batch_size = train_loader.batch_size  # 获取批次大小

    for epoch in range(10):  # 训练多个 epoch
        for batch_idx, (inputs, labels) in enumerate(train_loader):  # 从 DataLoader 中获取批次数据
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()  # 清空梯度

            # 获取学生模型的输出
            student_outputs = global_model(inputs)

            # 计算当前批次对应的教师模型的平均输出
            start_idx = batch_idx * batch_size  # 当前批次在整个数据中的起始索引
            end_idx = start_idx + inputs.size(0)  # 当前批次的结束索引
            avg_teacher_output = teachers_outputs[start_idx:end_idx].to(device)

            # 确保教师输出和学生输出的形状匹配
            if avg_teacher_output.size(0) != inputs.size(0):
                raise ValueError(
                    f"Teacher outputs batch size {avg_teacher_output.size(0)} does not match student outputs batch size {inputs.size(0)}"
                )

            # 计算蒸馏损失
            distillation_loss = knowledge_distillation_loss(avg_teacher_output, student_outputs, T)

            # 计算硬损失（真实标签的交叉熵损失）
            hard_loss = F.cross_entropy(student_outputs, labels)

            # 计算原型损失
            num_classes = len(torch.unique(labels))
            prototype_loss = compute_prototype_loss(student_outputs, labels, num_classes)

            # 结合所有损失
            loss = alpha * distillation_loss + (1 - alpha) * (hard_loss + prototype_loss)

            # 结合蒸馏损失和硬损失
            #loss = alpha * distillation_loss + (1 - alpha) * hard_loss

            # 反向传播并更新权重
            loss.backward()
            optimizer.step()

            # 打印训练过程中的信息
            if batch_idx % 10 == 0:
                print(f'KD Epoch : {epoch} | Batch : {batch_idx} | Loss: {loss.item():.6f}')

    return global_model

def distillation_teachers_to_student(teachers_outputs, global_model, train_loader, device, T=5.0, alpha=0.5, args=None):
    # 获取学习率，确保 args 存在并且其中包含 lr
    if args is None or not hasattr(args, 'lr'):
        raise ValueError("args should contain 'lr' as the learning rate.")

    lr = args.lr  # 从 args 中提取学习率
    momentum = args.momentum  # 从 args 中提取动量

    global_model.train()
    global_model = global_model.to(device)
    optimizer = torch.optim.SGD(global_model.parameters(), lr=lr, momentum=momentum)

    # 每个批次训练时，获取对应的 teacher 输出
    batch_size = train_loader.batch_size  # 获取批次大小

    for epoch in range(10):  # 训练多个 epoch
        for batch_idx, (inputs, labels) in enumerate(train_loader):  # 从 DataLoader 中获取批次数据
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()  # 清空梯度

            # 获取学生模型的输出
            student_outputs = global_model(inputs)

            # 计算当前批次对应的教师模型的平均输出
            start_idx = batch_idx * batch_size  # 当前批次在整个数据中的起始索引
            end_idx = start_idx + inputs.size(0)  # 当前批次的结束索引
            avg_teacher_output = teachers_outputs[start_idx:end_idx].to(device)

            # 确保教师输出和学生输出的形状匹配
            if avg_teacher_output.size(0) != inputs.size(0):
                raise ValueError(
                    f"Teacher outputs batch size {avg_teacher_output.size(0)} does not match student outputs batch size {inputs.size(0)}"
                )

            # 计算蒸馏损失
            distillation_loss = knowledge_distillation_loss(avg_teacher_output, student_outputs, T)

            # 计算硬损失（真实标签的交叉熵损失）
            hard_loss = F.cross_entropy(student_outputs, labels)

            # 计算关系损失
            relation_loss = compute_relation_loss(student_outputs, avg_teacher_output)

            # 结合所有损失
            loss = alpha * distillation_loss + (1 - alpha) * (hard_loss + 0.1 * relation_loss)

            # 结合蒸馏损失和硬损失
            #loss = alpha * distillation_loss + (1 - alpha) * hard_loss

            # 反向传播并更新权重
            loss.backward()
            optimizer.step()

            # 打印训练过程中的信息
            if batch_idx % 10 == 0:
                print(f'KD Epoch : {epoch} | Batch : {batch_idx} | Loss: {loss.item():.6f}')

    return global_model

def knowledge_distillation_loss(teacher_outputs, student_outputs, T):
    # 检查教师输出是否有批次维度，如果没有，则添加
    if teacher_outputs.dim() == 1:
        teacher_outputs = teacher_outputs.view(1, -1)  # 使用 view 替代 unsqueeze，保持代码简洁

    # 计算软标签
    soft_teacher = F.log_softmax(teacher_outputs / T, dim=-1)
    soft_student = F.log_softmax(student_outputs / T, dim=-1)

    # 计算 KL 散度损失
    loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (T ** 2)

    return loss


def compute_prototype_loss(outputs, labels, num_classes):
    """计算原型损失"""
    prototypes = []
    for i in range(num_classes):
        class_outputs = outputs[labels == i]
        if class_outputs.size(0) > 0:
            prototypes.append(class_outputs.mean(dim=0))
    prototypes = torch.stack(prototypes)

    # 计算原型损失
    loss = 0.0
    for i in range(num_classes):
        class_outputs = outputs[labels == i]
        if class_outputs.size(0) > 0:
            loss += ((class_outputs - prototypes[i]) ** 2).mean()

    return loss



def compute_relation_loss(student_outputs, teacher_outputs, num_pairs=100):
    """
    计算基于样本对的关系损失。

    Parameters:
    - student_outputs: 学生模型的输出 (batch_size, num_classes)
    - teacher_outputs: 教师模型的输出 (batch_size, num_classes)
    - num_pairs: 随机抽样的样本对数量

    Returns:
    - loss: 样本对关系损失
    """
    batch_size = student_outputs.size(0)

    # 随机选择样本对的索引 (i, j)
    if batch_size > 1:
        indices = torch.randint(0, batch_size, (num_pairs, 2))
    else:
        raise ValueError("Batch size must be larger than 1 to compute sample pairs.")

    relation_loss = 0.0
    for idx_pair in indices:
        i, j = idx_pair[0], idx_pair[1]

        # 计算教师模型和学生模型的输出差异
        diff_teacher = teacher_outputs[i] - teacher_outputs[j]
        diff_student = student_outputs[i] - student_outputs[j]

        # 计算差异之间的损失
        relation_loss += F.mse_loss(diff_student, diff_teacher)

    return relation_loss / num_pairs  # 返回平均关系损失


def test_inference(args, model, test_dataset):
    """ Returns the test accuracy and loss.
    """

    model.eval()
    loss, total, correct = 0.0, 0.0, 0.0

    device = 'cuda' if args.gpu else 'cpu'
    criterion = nn.NLLLoss().to(device)
    testloader = DataLoader(test_dataset, batch_size=128,
                            shuffle=False)

    for batch_idx, (images, labels) in enumerate(testloader):
        images, labels = images.to(device), labels.to(device)

        # Inference
        outputs = model(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()

        # Prediction
        _, pred_labels = torch.max(outputs, 1)
        pred_labels = pred_labels.view(-1)
        correct += torch.sum(torch.eq(pred_labels, labels)).item()
        total += len(labels)

    accuracy = correct/total
    return accuracy, loss


def test_inference_and_save_labels(args, model, test_dataset, filename='predictions.txt'):
    # Ensure the model is in evaluation mode
    model.eval()

    all_labels = []
    all_preds = []

    # Set up DataLoader for the test dataset
    test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False)
    # Check if GPU is available and set device accordingly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Iterate through the test dataset
    with torch.no_grad():  # No need to compute gradients
        for images, labels in test_loader:
            images = images.to(device)  # Move images to the correct device
            labels = labels.to(device)  # Move labels to the correct device

            # Get the model's predictions
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # Store the true labels and predicted labels
            all_labels.extend(labels.cpu().numpy())  # Move labels to CPU and convert to numpy array
            all_preds.extend(preds.cpu().numpy())  # Move predictions to CPU and convert to numpy array

    # Save the true labels and predicted labels to a file
    with open(filename, 'w') as f:
        for true_label, pred_label in zip(all_labels, all_preds):
            f.write(f"True Label: {true_label}, Predicted Label: {pred_label}\n")

    print(f"Labels and predictions saved to {filename}")
    return all_labels, all_preds
