import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json, random

with open("a.txt") as df:
    data = json.load(df)
    x, y, z = zip(*random.sample(data, 5000))

fig = plt.figure()
ax = fig.add_subplot(projection='3d')

ax.scatter(x, y, z)
plt.show()