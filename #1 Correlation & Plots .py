import pandas as pd
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pylab as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm
########### Read and Analysis ##############
housing= pd.read_csv(r"Ames_Housing_Data .tsv" ,sep="\t" )
print(housing.head())
housing.info()
print(housing["SalePrice"].describe())
print(housing["Sale Condition"].value_counts())

############ Correlations ###############
house_num=housing.select_dtypes(include=['float64' , 'int64'])
house_num_corr=house_num.corr()['SalePrice'][:-1]
top_features=house_num_corr[abs(house_num_corr) >0.5]
print("The top features correlated to Sale price are" , top_features)

########### Building pairplots for identifying outliers ####################
for i in range(0, len(house_num.columns),5):
    sns.pairplot(data=house_num , x_vars=house_num.columns[i:i+5], y_vars=['SalePrice'])
    plt.show()

########## Log Transformation for normal Distribution ##############(skewness of bell curve :0.5 to -0,5)
sp_untransformed = sns.displot(housing['SalePrice'])
plt.show()

print("Skewness : %f " % housing["SalePrice"].skew())
log_transformed = np.log(housing['SalePrice'])
sp_transformed = sns.displot(log_transformed)
plt.show()
print("New Skewness : " , (log_transformed).skew())