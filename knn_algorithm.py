import pandas as pd
import matplotlib.pylab as pt
import sklearn.neighbors as knn
mydata = pd.read_csv("salary.csv")
x = mydata[['experience']]
y = mydata[['salary']]
pt.scatter(x,y)
pt.show()
model = knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
print(model.predict([[4.5]]))