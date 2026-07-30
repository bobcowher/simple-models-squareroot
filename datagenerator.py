import torch
import numpy as np

class DataGenerator():

    def __init__(self, max):

        self.max = max
        self.max_output = self.max ** 2

    def get_batch(self, batch_size):
        x = np.random.randint(0, self.max, (batch_size,))
        y = x ** 2

        return x, y

    def get_batch_normalized(self, batch_size):
        x, y = self.get_batch(batch_size)

        return (x / self.max_output), (y / self.max_output)

