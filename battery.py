import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Load the dataset
data = pd.read_csv('Battery_RUL.csv')

# Splitting the dataset into features (X) and target (y)
X = data.drop('RUL', axis=1)
y = data['RUL']

# Splitting the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Random Forest regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train the model
rf_model.fit(X_train, y_train)

# Save the trained model
joblib.dump(rf_model, 'random_forest_model.pkl')

# Load the trained model
loaded_rf_model = joblib.load('random_forest_model.pkl')

# Get input parameters from the user
Cycle_Index = int(input("Enter Cycle_Index: "))
Discharge_Time = int(input("Discharge_Time(s): "))
Decrement = float(input("Enter Decrement(3.6-3.4V (s))"))
MaxVoltage = float(input("Enter Max. Voltage Dischar. (V) "))
MinVoltage = float(input("Enter Min. Voltage Charg. (V) "))
Time = float(input("Enter Time at 4.15V (s) "))
Time_constant= float(input("Enter Time constant current (s) "))
Charging_time = int(input("Enter Charging time (s) "))



# Create a DataFrame for the input data
input_data = pd.DataFrame({
    'Cycle_Index': [Cycle_Index],
    'Discharge_Time': [Discharge_Time],
    'Decrement': [Decrement],
    'MaxVoltage': [MaxVoltage],
    'MinVoltage': [MinVoltage],
    'Time': [Time],
    'Time_constant': [Time_constant],
    'Charging_time': [Charging_time],

})

# Make a prediction using the loaded model
predicted = loaded_rf_model.predict(input_data)[0]
print("The remaining usefule life of the battery is ",predicted)
# if predicted<0.5:
#     print("Person does not have heart disease")
# else:
#     print("Person has heart disease")
