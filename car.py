import pandas as pd
import numpy as np

import streamlit as st
st.title("Car Price prediction")

data =pd.read_csv(r"D:\car_price_prediction\car_price_prediction_ (1).csv")
df=pd.DataFrame(data)

df.drop_duplicates()

df.isnull().sum()

from sklearn.tree import DecisionTreeRegressor

robo=DecisionTreeRegressor()

x=df[["Year","Engine Size","Mileage"]]
y=df["Price"]

robo.fit(x,y)

year=st.number_input("Enter your car year")

engine =st.number_input("Enter engine size")

mileage = st.number_input("Enter ur mileage")

if st.button("Predict"):
    new1=[[year,engine,mileage]]
    result=robo.predict(new1)

    st.write("Car price is :",result)