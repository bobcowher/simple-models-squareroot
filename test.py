from numpy import dtype, ma, mod
import torch
from torch.nn.functional import leaky_relu
from datagenerator import DataGenerator
from model import Model
import torch.nn.functional as F

dg = DataGenerator(max=10)

model = Model(fc_dim=128) 

model.load()

input = torch.tensor([2 / dg.max], dtype=torch.float)

output = model(input)

output_scaled = output.item() * dg.max_output

print(output_scaled)
