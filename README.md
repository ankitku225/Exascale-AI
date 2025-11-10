# APU Electricity Demand Forecasting System (Node.js/Next.js/Docker)

This project delivers an end-to-end prototype for 10-minute electricity demand prediction, incorporating time, weather, and localized holiday proxies.

## 1. Project Components

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Brain** | RandomForestRegressor (`forecaster.pkl`) | The trained machine learning model. |
| **Waiter** | Node.js/Express (`server.js`) | API to load the model (via Python subprocess) and serve predictions/data. |
| **Display** | Next.js/React (`frontend/`) | Minimal dashboard to visualize the forecast and contextual data. |
| **Box** | Docker (`Dockerfile`) | Packages the entire Python and Node.js environment for deployment. |

## 2. Build and Run Instructions

### Prerequisites:
1.  **Docker** must be installed and running.
2.  **Node.js/npm** must be installed locally to run the Next.js frontend.
3.  Ensure `forecaster.pkl` and `utility_consumption_features.csv` are in the project root.

### Step A: Build the Docker Image (Backend + Python)

Navigate to the project root directory and build the unified image. This command packages Python, Node.js, and all dependencies:

```bash
docker build -t apu-forecaster:latest .
# OR
docker build --no-cache -t apu-forecaster:latest .

### Step B: Run the Express API Container (Backend)
docker run -d -p 8000:8000 --name apu-api apu-forecaster:latest

### Step C: Run the Next.js Frontend (Display)
Navigate to the frontend directory and install dependencies:
cd frontend
npm install # Install Next.js dependencies
npm run dev # Start the frontend on http://localhost:3000

### Step D: Access the Application
Open your browser and navigate to http://localhost:3000 to view the application.

### Add Section 3: Model Architecture and Data Compliance
## 3. Project Compliance and Technical Justification (Milestones 2 & 3)

### Core Model & Feature Set:
* **Architecture:** **RandomForestRegressor** was chosen because **EDA revealed strong non-linear relationships** (e.g., U-shaped temperature effect) and pronounced seasonality, which tree-based models handle better than traditional linear time-series models.
* **Key Features:** The model is highly reliant on:
    * **Autoregressive (AR):** `Load_Lag_144` (Load 24 hours prior).
    * **Cyclical:** `Hour_sin`, `Hour_cos`.

### Data Complexity Integration:
The project meets the requirement for real-world complexity:
1.  **Weather Data:** The `predict.py` script uses the **live OpenWeatherMap 5-day/3-hour forecast API** for Dhanbad, interpolating the results to the 10-minute feature blocks.
2.  **Localized Holidays:** The system uses an embedded list of **sourced localized BCCL/Coalfield industrial holidays and Jharkhand state festivals** to create the `IsHoliday` predictor, ensuring non-generic accuracy.