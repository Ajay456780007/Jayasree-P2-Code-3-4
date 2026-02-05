import numpy as np
import pandas as pd
import os

feat1 = np.random.rand(100,12532)
label1 = np.random.randint(0,20,size=(100,))

# feat2 = np.random.rand(100,256)

os.makedirs("data_loader/DB",exist_ok=True)
np.save(f"data_loader/DB/Features.npy",feat1)
np.save(f"data_loader/DB/Labels.npy",label1)