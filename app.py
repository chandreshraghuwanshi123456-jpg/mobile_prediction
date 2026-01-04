import streamlit as st
import pickle
import numpy as np

# 1. Load the Model and Scaler Bundle
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)

model = data['model']
scaler = data['scaler']

# 2. App Title and Description
st.title("📱 Mobile Price Predictor")
st.write("Enter the phone specifications below to predict its price range.")

# 3. Create Input Fields for the User
# (We only take the most important features to keep the UI clean, 
# but you can add all 20 if you want. Here are the top 4 for example.)
col1, col2 = st.columns(2)

with col1:
    ram = st.number_input("RAM (MB)", min_value=256, max_value=8000, value=2000)
    battery_power = st.number_input("Battery Power (mAh)", min_value=500, max_value=6000, value=3000)

with col2:
    px_height = st.number_input("Pixel Height", min_value=0, max_value=1960, value=1000)
    px_width = st.number_input("Pixel Width", min_value=0, max_value=1998, value=1000)

# Note: The model expects 20 inputs. 
# For this demo, we will fill the other 16 inputs with "average" values 
# so the model doesn't crash.
# (In a real app, you would ask for all of them or retrain the model on just these 4).

# 4. The "Predict" Button logic
if st.button("Predict Price"):
    # Create the full input array (20 features)
    # We use 0 or averages for the missing features just to make it run
    input_data = [
        battery_power, # 0: battery
        1,             # 1: blue (bluetooth)
        2.5,           # 2: clock_speed
        1,             # 3: dual_sim
        5,             # 4: fc (front camera)
        1,             # 5: four_g
        32,            # 6: int_memory
        0.5,           # 7: m_dep
        140,           # 8: mobile_wt
        4,             # 9: n_cores
        10,            # 10: pc
        px_height,     # 11: px_height
        px_width,      # 12: px_width
        ram,           # 13: ram
        12,            # 14: sc_h
        7,             # 15: sc_w
        15,            # 16: talk_time
        1,             # 17: three_g
        1,             # 18: touch_screen
        1              # 19: wifi
    ]
    
    # CRITICAL: Reshape and Scale
    input_reshaped = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_reshaped)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    
    # map result to text
    price_map = {0: "Low Cost", 1: "Medium Cost", 2: "High Cost", 3: "Very High Cost"}
    result = price_map.get(prediction, "Unknown")
    
    st.success(f"Predicted Price Range: **{result}**")