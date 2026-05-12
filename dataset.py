import torch
from torch.utils.data import Dataset
import pandas as pd

class ECGDataset(Dataset):
    def __init__(self, file):
        df = pd.read_csv(file)
        self.X = df.iloc[:, :-1].values
        self.y = df.iloc[:, -1].values

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y