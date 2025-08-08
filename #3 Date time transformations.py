import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

#from sklearn.preprocessing import StandardScaler
#from sklearn.decomposition import PCA

data = pd.read_excel("airlines_data.xlsx")
print(data.head())
print(data['Airline'].unique().tolist())


##### combining multiple columns of similar company
#####use the numpy where() function to locate and combine the two categories.
data['Airline'] = np.where(data['Airline']=='Vistara Premium economy', 'Vistara', data['Airline'])
data['Airline'] = np.where(data['Airline']=='Jet Airways Business', 'Jet Airways', data['Airline'])
data['Airline']=np.where(data['Airline']=='Multiple carriers Premium economy'  , 'Multiple carriers' , data['Airline'])
print(data['Airline'].unique().tolist())

##### Label encoding vs one-hot encoding
### Label encoding : values are manually assigned to the corresponding keys using the replace() function.
data1 = pd.get_dummies(data=data, columns = ['Airline', 'Source', 'Destination'])
print(data1.shape)
print(data.shape)

data1.replace({"non-stop":0 , "1 stop":1 , "2 stop": 2 , " 3 stop":3 , " 4 stop":4 }, inplace=True)
print(data1.head())

########### DATE TIME TRANSFORMATIONS ############

