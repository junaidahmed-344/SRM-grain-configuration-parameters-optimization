import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.svm import SVC
from dataset_gen import dataset_generate

X, y = dataset_generate(1000)

def plot_3d_decision_boundary(X, y):
    idx = [0, 4, 5] 
    X_toy = X[:, idx]
    model_3d = SVC(kernel='linear', C=1.0)
    model_3d.fit(X_toy, y)

    fig = plt.figure(figsize=(12,8))
    ax = fig.add_subplot(111, projection='3d')
    x_min, x_max = X_toy[:, 0].min(), X_toy[:, 0].max()
    y_min, y_max = X_toy[:, 1].min(), X_toy[:, 1].max()
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 10), np.linspace(y_min, y_max, 10))

    w = model_3d.coef_[0]
    b = model_3d.intercept_[0]
    zz = (-w[0] * xx - w[1] * yy - b) / w[2]

    ax.plot_surface(xx, yy, zz, color='blue', alpha=0.3, label='Hyperplane')

    ax.scatter(X_toy[y==1, 0], X_toy[y==1, 1], X_toy[y==1, 2], c='green', s=50, label='Neutral (1)')
    ax.scatter(X_toy[y==0, 0], X_toy[y==0, 1], X_toy[y==0, 2], c='red', s=20, alpha=0.3, label='Bad (0)')


    ax.set_xlabel('Web Fraction (wf)')
    ax.set_ylabel('Angle (eta)')
    ax.set_zlabel('Epsilon')
    ax.set_title('Linear SVM Hyperplane')
    
    # Custom legend for surface (plot_surface doesn't support labels well automatically)
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', label='Neutral (1)', markerfacecolor='green', markersize=10),
                       Line2D([0], [0], marker='o', color='w', label='Bad (0)', markerfacecolor='red', markersize=8),
                       Line2D([0], [0], color='blue', lw=2, label='Hyperplane (Linear Boundary)')]
    ax.legend(handles=legend_elements)
    
    plt.show()

plot_3d_decision_boundary(X, y)