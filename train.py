from numpy import dtype, ma
import torch
from torch.nn.functional import leaky_relu
from datagenerator import DataGenerator
from model import Model
import torch.nn.functional as F

dg = DataGenerator(max=100)

model = Model(fc_dim=64) 

epochs = 100
learning_rate = 0.0001

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)



for i in range(epochs):

    x, y = dg.get_batch_normalized(16)

    x = torch.tensor(x, dtype=torch.float)

    y_pred = model(x)

    loss = F.mse_loss(y, y_pred)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    print(loss.item())





