"""Generate Dataset for the DartBoard problem

x1 x2 result
x1, and x2 are the coordinates in 2D space
"""

__author__ = "MVS Prabash"
__version__ = "1.0.0"

import random
import csv

r = 0.8         # radius

n = 5000        # size of the dataset
train_size = 4000
test_size  = 1000

data = []

for _ in range(n):
    x1 = random.uniform(-1, 1)
    x2 = random.uniform(-1, 1)

    y = 1 if x1 * x1 + x2 * x2 <= r * r else 0

    data.append([x1, x2, y])

with open("train.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerows(data[:train_size])

with open("test.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerows(data[n - test_size:])

