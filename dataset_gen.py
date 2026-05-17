import numpy as np
import pandas as pd
import joblib
from sklearn.svm import SVC
from Burnback_analysis import burnback_analysis
from sigma_calc import compute_sigma
def dataset_generate(n_sam = 1000):
    X,y = [],[]

    for _ in range(n_sam):
     wf =  np.random.uniform(0.4,0.6)
     r1 = np.random.uniform(1, 2)
     r2 = np.random.uniform(1, 2)
     N  = np.random.randint(6, 12)
     eta = np.random.uniform(20, 60)
     epsilon = np.random.uniform(0.6, 0.95)
     params = [wf,r1,r2,N,eta,epsilon]
     _, Ab =  burnback_analysis(params)
     sigma =  compute_sigma(Ab)

     label = 1 if sigma < 0.08 else 0

     X.append(params)
     y.append(label)

    return np.array(X), np.array(y)

# Create a DataFrame for easier analysis
X, y = dataset_generate(1000)

""""
columns = ['wf', 'r1', 'r2', 'N', 'eta', 'epsilon']
df = pd.DataFrame(X, columns=columns)
df['label'] = y

# Look at the first 10 rows
print(df.head(20))
"""
model = SVC(kernel='rbf', probability=True)
model.fit(X,y)
joblib.dump(model,'srm_svc_model.pkl')
print("model save succesfully")
    