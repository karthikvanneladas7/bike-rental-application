import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dataset = pd.read_csv(r"C:\Users\karth\Downloads\Salary_Data.csv")

x= dataset.iloc[:,:-1]
y= dataset.iloc[:,1]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=0)


from sklearn.linear_model import LinearRegression
regressor=LinearRegression()
regressor.fit(x_train,y_train)

ypred=regressor.predict(x_test)
comparsion = pd.DataFrame({'Actual':y_test,'Prediction':ypred})
print(comparsion)

plt.scatter(x_test,y_test,color='Red')
plt.plot(x_train,regressor.predict(x_train),color='blue')
plt.title('salaries of employess based on salary')
plt.xlabel('Experience')
plt.ylabel('salaries')
plt.show()

m_slope = regressor.coef_
print(m_slope)

c_intercept= regressor.intercept_
print(c_intercept)

y_12yr_exp=m_slope * 12 + c_intercept
print(y_12yr_exp)

y_20yr_exp=m_slope* 20+c_intercept
print(y_20yr_exp)

bias= regressor.score(x_train,y_train)
print(bias)
variance =regressor.score(x_test, y_test)
print(variance)

#stats concept in ml -simple regression model
dataset.mean()
dataset['Salary'].mean()
dataset['YearsExperience'].mean()

dataset.median()
dataset['Salary'].median()
dataset['YearsExperience'].median()

dataset['Salary'].mode()
dataset.var()
dataset['Salary'].var()

dataset.std()
dataset['Salary'].std()
dataset['YearsExperience'].std()

from scipy.stats import variation
variation(dataset.values)

dataset.corr()
dataset['Salary].corr()