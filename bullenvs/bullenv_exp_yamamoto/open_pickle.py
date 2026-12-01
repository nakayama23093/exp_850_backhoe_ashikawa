import pickle as pkl
import matplotlib.pyplot as plt

with open("./obs.pkl",'rb') as f:
    data = pkl.load(f)
print(data)
print(len(data['terrain']))
for i in range(1):
    plt.imshow(data['terrain'])
    plt.show()