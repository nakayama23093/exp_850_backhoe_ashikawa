import pickle as pkl
import matplotlib.pyplot as plt

with open("./data_scoop.pkl",'rb') as f:
    data = pkl.load(f)
print(data)
# print(len(data['terrain']))
print(len(data['obs']))
for i in range(1):
    # plt.imshow(data['terrain'])
    obs = data['obs']
    plt.imshow(obs[0])
    plt.show()