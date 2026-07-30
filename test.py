from numpy import dtype, ma, mod
import torch
from torch.nn.functional import leaky_relu
from datagenerator import DataGenerator
from model import Model
import torch.nn.functional as F

dg = DataGenerator(max=100)

model = Model(fc_dim=128) 

model.load()

input = torch.tensor([2], dtype=torch.float)

output = model(input)

print(output)
