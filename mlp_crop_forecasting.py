#import necessary libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Function to standardize 'Area' and 'Year' columns
def standardize_keys(df):
    df['Area'] = df['Area'].astype(str).str.strip()
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce').astype('Int64')
    df = df.dropna(subset=['Year'])
    df['Year'] = df['Year'].astype(int)
    return df

# Function to aggregate dataset
def aggregate_dataset(df, value_col):
    """
    Aggregates dataset to one row per Area-Year
    using mean of numeric values.
    """
    return (
        df
        .groupby(['Area', 'Year'], as_index=False)[value_col]
        .mean()
    )

# Load and preprocess datasets
crop = pd.read_csv("data/crop_production.csv")
crop = crop[['Area', 'Item', 'Year', 'Value']]
crop.columns = ['Area', 'Crop_Product', 'Year', 'Crop_Production_Value']
crop = standardize_keys(crop)
crop = aggregate_dataset(crop, 'Crop_Production_Value')

emissions = pd.read_csv("data/emissions.csv")
emissions = emissions[['Area', 'Item', 'Year', 'Value']]
emissions.columns = ['Area', 'Emission_Type', 'Year', 'Emission_Value']
emissions = standardize_keys(emissions)
emissions = aggregate_dataset(emissions, 'Emission_Value')

employment = pd.read_csv("data/employment.csv")
employment = employment[['Area', 'Element', 'Year', 'Value']]
employment.columns = ['Area', 'Employment_Sector', 'Year', 'Employment_Value']
employment = standardize_keys(employment)
employment = aggregate_dataset(employment, 'Employment_Value')

exchange = pd.read_csv("data/exchange_rate.csv")
exchange = exchange[['Area', 'Year', 'Value']]
exchange.columns = ['Area', 'Year', 'Exchange_Rate']
exchange = standardize_keys(exchange)
exchange = aggregate_dataset(exchange, 'Exchange_Rate')

fertilizers = pd.read_csv("data/fertilizers.csv")
fertilizers = fertilizers[['Area', 'Item', 'Year', 'Value']]
fertilizers.columns = ['Area', 'Fertilizer_Type', 'Year', 'Fertilizer_Value']
fertilizers = standardize_keys(fertilizers)
fertilizers = aggregate_dataset(fertilizers, 'Fertilizer_Value')

food_balance = pd.read_csv("data/food_balance.csv")
food_balance = food_balance[['Area', 'Item', 'Year', 'Value']]
food_balance.columns = ['Area', 'Food_Balance_Item', 'Year', 'Food_Balance_Value']
food_balance = standardize_keys(food_balance)
food_balance = aggregate_dataset(food_balance, 'Food_Balance_Value')

food_security = pd.read_csv("data/food_security.csv")
food_security = food_security[['Area', 'Item', 'Year', 'Value']]
food_security.columns = ['Area', 'Food_Security_Item', 'Year', 'Food_Security_Value']
food_security = standardize_keys(food_security)
food_security = aggregate_dataset(food_security, 'Food_Security_Value')

food_trade = pd.read_csv("data/food_trade.csv")
food_trade = food_trade[['Area', 'Item', 'Year', 'Value']]
food_trade.columns = ['Area', 'Food_Trade_Item', 'Year', 'Food_Trade_Value']
food_trade = standardize_keys(food_trade)
food_trade = aggregate_dataset(food_trade, 'Food_Trade_Value')

# Merge datasets on 'Area' and 'Year'
df = crop \
    .merge(emissions, on=['Area', 'Year'], how='left') \
    .merge(employment, on=['Area', 'Year'], how='left') \
    .merge(exchange, on=['Area', 'Year'], how='left') \
    .merge(fertilizers, on=['Area', 'Year'], how='left') \
    .merge(food_balance, on=['Area', 'Year'], how='left') \
    .merge(food_security, on=['Area', 'Year'], how='left') \
    .merge(food_trade, on=['Area', 'Year'], how='left')

# Check the shape of the merged dataframe
print("Merged DF shape:", df.shape)

# Prepare data for modeling
df['Crop_Production_Value'] = df['Crop_Production_Value'].shift(-3)
df.dropna(inplace=True)

# Handle missing values by filling with median
df.fillna(df.median(numeric_only=True), inplace=True)

# One-hot encode categorical variables
df = pd.get_dummies(df, drop_first=True)

X = df.drop('Crop_Production_Value', axis=1)
y = df['Crop_Production_Value']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

# Compile the model
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# Train the model
model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop]
)

# Evaluate the model
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2:", r2_score(y_test, y_pred))


