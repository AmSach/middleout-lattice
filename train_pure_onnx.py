import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class ByteDataset(Dataset):
    def __init__(self, file_path, seq_len=256):
        with open(file_path, 'rb') as f:
            self.data = list(f.read())
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.data) - self.seq_len
        
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

class TransformerModel(nn.Module):
    def __init__(self, vocab_size=256, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 1000, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)
        
    def forward(self, x):
        seq_len = x.size(1)
        x = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
        x = self.transformer_encoder(x)
        x = self.fc(x)
        return x[:, -1, :] # Return last position logits

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    dataset = ByteDataset("stb_image.h", seq_len=256)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model = TransformerModel(vocab_size=256).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(10): # Train for 10 epochs
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader)}")
        
    # Export to ONNX
    model.eval()
    dummy_input = torch.zeros(1, 256, dtype=torch.long).to(device)
    torch.onnx.export(model, dummy_input, "pure_model.onnx",
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {1: "seq_len"}})
    print("Model saved to pure_model.onnx")

if __name__ == "__main__":
    train()
