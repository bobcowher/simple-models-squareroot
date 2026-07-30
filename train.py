from numpy import dtype, ma
import torch
from torch.nn.functional import leaky_relu
from datagenerator import DataGenerator
from model import Model
import torch.nn.functional as F

dg = DataGenerator(max=100)

model = Model(fc_dim=128) 

epochs = 500
learning_rate = 0.001
batch_size = 16

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)



for i in range(epochs):

    x, y = dg.get_batch_normalized(batch_size)

    x = torch.tensor(x, dtype=torch.float).reshape(batch_size, 1)
    y = torch.tensor(y, dtype=torch.float).reshape(batch_size, 1)


    y_pred = model(x)
    
    # print(f"X: {x.shape}")
    # print(f"y: {y.shape}")
    # print(f"y_pred: {y_pred.shape}")
    
    loss = F.mse_loss(y_pred, y)
    
    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if(i % 10 == 0):
        print(f"Completed epoch {i} with loss {loss.item()}")
        model.save()





