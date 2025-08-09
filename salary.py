import pandas as pd
import matplotlib.pyplot as pt
import sklearn.linear_model as Lm
mydata = pd.read_csv("salary.csv")
x = mydata[["experience"]]
y = mydata[["salary"]]
pt.scatter(x,y)
pt.show()
model = Lm.LinearRegression()
model.fit(x,y)
print(model.predict([[4.5]]))