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
housing.info()

######## For removing known targeted outliers ##########
housing = housing.loc[housing['Gr Liv Area'] <= 4000,:]
print (" row no " , housing.shape[0])
print ("column nos" , housing.shape[1])
data= housing.copy() 

####### One hot encoding for cateogorical data ######
##### get_dummies method convert ctaeogorical data to binary data  when applied to a column with different categories 
# will produce a new column (variable) for each unique categorical value. 
# It will place a one in the column corresponding to the categorical value present for that observation.
# Increase no of columns of bool dtype.
one_hot_cols= housing.dtypes[housing.dtypes == object]
one_hot_cols=one_hot_cols.index.tolist()
print(housing[one_hot_cols].head())
       ### convert cateogorical data to dummies ###
housing=pd.get_dummies(housing , one_hot_cols , drop_first= True)
housing.info()     

####### Checking & showing of skewed columns of float type #####
float_cols = data.columns[data.dtypes == float]
skew_limit = 0.75
skew_vals = data[float_cols].skew()
skew_cols = (skew_vals
             .sort_values(ascending=False)
             .to_frame()
             .rename(columns={0:'Skew'})
             .query('abs(Skew) > {}'.format(skew_limit)))
skew_col_names = skew_cols.index.tolist() ##### note : skew_cols contain skew vals and not column names 


print(skew_cols)
for col in skew_col_names:
    if col in data.columns:  # Ensure the column exists in the DataFrame
        untrans = plt.hist(data[col].dropna())  # Drop NaN values before plotting
        plt.title("Before transform")
        plt.xlabel(col)
        plt.ylabel("value")
        plt.show()
        print(f"{col} old skewness: {data[col].skew()}")
        logtrans = np.log(data[col].replace(0, np.nan).dropna())  # Handle zero or NaN values for log transformation
        trans = plt.hist(logtrans)
        plt.title("After transform")
        plt.xlabel(col)
        plt.ylabel("value")
        plt.show()
        print(f"{col} new skewness: {logtrans.skew()}")
    else:
        print(f"Column '{col}' not found in the DataFrame")


print(data['House Style'].value_counts())  


