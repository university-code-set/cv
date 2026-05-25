import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_excel('mydata1.xlsx','2.3')
pd.pivot_table(data, index=['A'], columns=['B'], values=['C'], aggfunc=np.sum)