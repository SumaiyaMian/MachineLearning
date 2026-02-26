# HOUSE PRICE PREDICTION USING SIMPLE LINEAR REGRESSION

import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df=pd.read_excel("house_data.xlsx")

x=df[['Area_sqft']]
y=df[['price_lakhs']]

model=LinearRegression()
model.fit(x,y)

plt.scatter(x,y,label='Actual Data')
plt.plot(x,model.predict(x),label='Regression Line')
plt.xlabel("Area(sqft)")
plt.ylabel("price(in Lakhs)")
plt.title("Simple Linear Regression-House price Prediction")
plt.legend()
plt.show()

print("----House Price Prediction----")
area=float(input("Enter the area of the house in sqft:"))
predicted_price=model.predict(pd.DataFrame({'Area_sqft': [area]}))[0][0]
print(f"\nEstimated House Price For {area} sqft = {predicted_price:.2f} Lakhs")
sqft = f"{predicted_price:.2f} Lakhs"


plt.scatter(x,y,label='Training Data')
plt.plot(x,model.predict(x),label='Regression Line')
plt.scatter(area,predicted_price,s=100,label='Your Input Point')
plt.xlabel("Area(sqft)")
plt.ylabel("price(in Lakhs)")
plt.title("Predicted price visualization")
plt.legend()
plt.show()