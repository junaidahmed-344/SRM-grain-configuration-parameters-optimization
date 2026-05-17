import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.svm import SVC
from dataset_gen import dataset_generate

X, y = dataset_generate(1000)

def plot_3d_decision_boundary(X, y):
    idx = [0, 4, 5] 
    X_toy = X[:, idx]
    model_3d = SVC(kernel='rbf', C=1.0)
    model_3d.fit(X_toy, y)

    fig = plt.figure(figsize=(12,8))
    ax = fig.add_subplot(111, projection='3d')
    x_range = np.linspace(X_toy[:,0].min(), X_toy[:,0].max(), 20)
    y_range = np.linspace(X_toy[:,1].min(), X_toy[:,1].max(), 20)
    z_range = np.linspace(X_toy[:,2].min(), X_toy[:,2].max(), 20)

    XX, YY, ZZ = np.meshgrid(x_range, y_range, z_range)

    grid_points = np.c_[XX.ravel(), YY.ravel(), ZZ.ravel()]
    decision_values = model_3d.decision_function(grid_points)
    decision_values = decision_values.reshape(XX.shape)

    mask = np.abs(decision_values) < 0.1 # Points very close to the boundary
    ax.scatter(XX[mask], YY[mask], ZZ[mask], color='blue', alpha=0.1, label='Decision Surface')

    ax.scatter(X_toy[y==1, 0], X_toy[y==1, 1], X_toy[y==1, 2], c='green', s=50, label='Neutral (1)')
    ax.scatter(X_toy[y==0, 0], X_toy[y==0, 1], X_toy[y==0, 2], c='red', s=20, alpha=0.3, label='Bad (0)')

    ax.set_xlabel('Web Fraction (wf)')
    ax.set_ylabel('Angle (eta)')
    ax.set_zlabel('Epsilon')
    plt.title('3D SVM Decision Space')
    plt.legend()
    plt.show()

plot_3d_decision_boundary(X, y)
