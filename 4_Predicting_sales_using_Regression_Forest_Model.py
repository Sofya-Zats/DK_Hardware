# -*- coding: utf-8 -*-
"""
Created on Thu Dec 11 23:08:31 2025

@author: SOFYA
"""
#Import required packages
import pandas as pd
import matplotlib.pyplot as mp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle

from sklearn.preprocessing import OneHotEncoder

#1. IMPORT  DATA
sales_data_for_model=pd.read_csv("data/Sold_next_30_days.csv")

sales_data_for_prediction=sales_data_for_model.copy(deep=True)

#USING PRETRAINED MODEL TO PREDICT SALES NEXT 30 DAYS

# SELECTING ONLY ROWS WHERE "Sold_Date_datetime_and_next_29_days" IS EMPTY AND NEEDS TO BE  PREDICTED
sales_data_for_prediction=sales_data_for_prediction.loc[(~sales_data_for_prediction["Sold_Date_datetime_and_next_29_days"].isna()) &(~sales_data_for_prediction["0-30 Days"].isna())]

#DROPPING OUTPUT COLUMN "Sold_Date_datetime_and_next_29_days"
sales_data_for_prediction=sales_data_for_prediction.drop("Sold_Date_datetime_and_next_29_days",axis=1)


#2. IMPORT PRETRAINED MODEL 
regressor=pickle.load(open("models/sales_prediction_random_forest_regression_model.p","rb"))

sales_data_for_model.info()
sales_data_for_prediction["Prediction_sales_next_30_days"]=regressor.predict(sales_data_for_prediction)

comparison=pd.merge(sales_data_for_model,sales_data_for_prediction,on=["Product_Id_Encoded","0-30 Days","30-60 Days","60-90 Days","Month","Day","DayOfYear"],how="left")
comparison["error"]=comparison["Prediction_sales_next_30_days"]-comparison["Sold_Date_datetime_and_next_29_days"]