import torch
import time

# -------------------------------
# TRAIN ONE EPOCH
# -------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()

        # Mixed precision support
        if scaler:
            with torch.cuda.amp.autocast():
                output = model(x)
                loss = criterion(output, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            output = model(x)
            loss = criterion(output, y)

            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss


# -------------------------------
# EVALUATION FUNCTION
# -------------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            output = model(x)
            loss = criterion(output, y)

            total_loss += loss.item()

            preds = output.argmax(dim=1)
            correct += (preds == y).sum().item()

    accuracy = correct / len(loader.dataset)
    return total_loss, accuracy


# -------------------------------
# TIMING FUNCTION (Bottleneck)
# -------------------------------
def epoch_time(start, end):
    return end - start


# -------------------------------
# ADAPTIVE LEARNING RATE
# -------------------------------
def adjust_learning_rate(optimizer, factor=0.5):
    for param_group in optimizer.param_groups:
        param_group['lr'] *= factor


# -------------------------------
# SAVE MODEL
# -------------------------------
def save_model(model, path="model.pth"):
    torch.save(model.state_dict(), path)


# -------------------------------
# LOAD MODEL
# -------------------------------
def load_model(model, path="model.pth"):
    model.load_state_dict(torch.load(path))
    return model