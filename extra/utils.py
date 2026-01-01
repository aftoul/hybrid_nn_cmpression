import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score
from tqdm import tqdm

def train(net, trainloader, testloader, criterion, optimizer, device, epochs=None):
    net.to(device)
    last_epoch_acc = None
    patience = 2
    strikes = 0
    epoch = 0
    while True:
        net.train()
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        test_acc = evaluate(net, testloader, device, verbose=False)
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(trainloader)}, Test Accuracy: {test_acc*100:.2f}%")
        epoch += 1
        if last_epoch_acc is not None and test_acc <= last_epoch_acc:
            strikes += 1
            if strikes >= patience:
                break
        else:
            strikes = 0
        if epochs is not None and epoch >= epochs:
            break
        last_epoch_acc = test_acc
    print("Finished Training")
    return last_epoch_acc


def evaluate(net, testloader, device, verbose=True, use_autocast=False):
    net.to(device)
    net.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for data in testloader:
            if isinstance(data, dict):
                batch = {k: v.to(device) for k, v in data.items()}
                inputs = {'input_ids': batch['input_ids'], 'attention_mask': batch['attention_mask']}
                labels = batch['labels']
                with torch.autocast(device.type, enabled=use_autocast):
                    outputs = net(**inputs).logits
            else:
                images, labels = data[0].to(device), data[1].to(device)
                with torch.autocast(device.type, enabled=use_autocast):
                    outputs = net(images)
            predicted = torch.argmax(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
    accuracy = accuracy_score(y_true, y_pred)
    if verbose:
        print(f"Accuracy on test data: {accuracy:.5f}")
    return accuracy


