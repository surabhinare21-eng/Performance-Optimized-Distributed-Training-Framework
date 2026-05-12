import torch
import time
from torch.utils.data import DataLoader

from models.model import ECGModel
from utils.dataset import ECGDataset
from utils.train_utils import (
    train_one_epoch,
    evaluate,
    adjust_learning_rate,
    save_model
)


device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = ECGDataset("data/ecg.csv")
loader = DataLoader(dataset, batch_size=32, shuffle=True)

input_size = dataset.X.shape[1]   # 🔥 auto-detect feature size
model = ECGModel(input_size).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()


scaler = torch.cuda.amp.GradScaler()


prev_loss = float('inf')


EPOCHS = 5

for epoch in range(EPOCHS):
    print(f"\n--- Epoch {epoch} ---")

    
    start_time = time.time()

    
    train_loss = train_one_epoch(
        model,
        loader,
        optimizer,
        criterion,
        device,
        scaler
    )

    
    end_time = time.time()
    epoch_duration = end_time - start_time

    
    val_loss, accuracy = evaluate(
        model,
        loader,
        criterion,
        device
    )

    
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Epoch Time: {epoch_duration:.2f} sec")

    
    if train_loss > prev_loss:
        print("⚠️ Loss increased → reducing learning rate")
        adjust_learning_rate(optimizer)

    prev_loss = train_loss

save_model(model, "model.pth")

print("\n✅ Training Complete & Model Saved!")