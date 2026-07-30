import torch.nn as nn
import torch.nn.functional as F
import torch
import os

class Model(nn.Module):

    def __init__(self, fc_dim):
        super().__init__()
        
        self.input = nn.Linear(1, fc_dim)
        self.fc1 = nn.Linear(fc_dim, fc_dim)
        self.output = nn.Linear(fc_dim, 1)
        
        self.model_file = "checkpoints/model.pt"

    def forward(self, x):
        x = F.relu(self.input(x))
        x = F.relu(self.fc1(x))
        x = F.sigmoid(self.output(x))
        return x

    def save(self):
        os.makedirs('checkpoints', exist_ok=True) 

        torch.save(self.state_dict(), self.model_file)
        

    def load(self):
        try:
            self.load_state_dict(torch.load(self.model_file))
            print("Successfully loaded model from ")
        except:
            print("No checkpoint file available")
