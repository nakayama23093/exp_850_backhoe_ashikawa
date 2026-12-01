import pickle as pkl
import matplotlib.pyplot as plt

with open("./information_average_data_(0, 0).pkl",'rb') as f:
    data = pkl.load(f)
print(data)
print(len(data["state"]))
for i in range(9):
    plt.imshow(data["state"][i])
    plt.show()