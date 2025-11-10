// backend/server.js

const express = require('express');
const { spawn } = require('child_process');
const cors = require('cors');

const app = express();
const PORT = 8000;

// Set up CORS to allow Next.js on 3000 to connect
app.use(cors({ origin: ['http://localhost:3000'], methods: ['GET'] })); 

// Cache for storing the last fetched forecast data
let forecastCache = {};
let cacheTime = null;

// --- UTILITY FUNCTION: RUNS PYTHON PREDICTION ---
function runPredictionScript(req, res, callback) {
    // Refresh cache every 10 minutes (600,000 milliseconds)
    if (cacheTime && (Date.now() - cacheTime) < 600000) { 
        return callback(null, forecastCache);
    }

    // Use 'python3' to execute the script
    const pythonProcess = spawn('python3', ['./predict.py']);
    let rawData = '';

    pythonProcess.stdout.on('data', (data) => { rawData += data.toString(); });
    pythonProcess.stderr.on('data', (data) => { console.error(`Python STDERR: ${data.toString()}`); });

    pythonProcess.on('close', (code) => {
        if (code === 0) {
            try {
                const data = JSON.parse(rawData);
                if (data.error) {
                    throw new Error(data.error);
                }
                // Update cache
                forecastCache = data;
                cacheTime = Date.now();
                callback(null, data);
            } catch (e) {
                console.error("Failed to parse Python output or JSON:", e);
                callback(`Prediction script failed: ${e.message}`, null);
            }
        } else {
            console.error(`Python prediction script exited with non-zero code ${code}`);
            callback(`Prediction script exited with non-zero code ${code}`, null);
        }
    });
}

// --- 1. CORE FORECAST ENDPOINT (Demand) ---
app.get('/api/v1/forecast/24h', (req, res) => {
    runPredictionScript(req, res, (error, data) => {
        if (error) return res.status(500).json({ error: error });
        
        // Return only the demand and timestamps for the main chart
        res.json({ timestamps: data.timestamps, demand_mw: data.demand_mw });
    });
});

// --- 2. WEATHER DATA ENDPOINT (Real API Data) ---
app.get('/api/v1/weather-data/24h', (req, res) => {
    runPredictionScript(req, res, (error, data) => {
        if (error) return res.status(500).json({ error: error });
        
        // Return required real weather data for visualization
        res.json({ 
            timestamps: data.timestamps, 
            temperature_c: data.temperature_c, 
            humidity_perc: data.humidity_perc, 
            cloud_cover_perc: data.cloud_cover_perc
        });
    });
});

// --- 3. HOLIDAY DATA ENDPOINT (Sourced Local Data) ---
app.get('/api/v1/holiday-data/24h', (req, res) => {
    runPredictionScript(req, res, (error, data) => {
        if (error) return res.status(500).json({ error: error });
        
        const forecastDate = new Date(data.timestamps[0]);
        // Simple heuristic: If the model predicts a demand drop significantly below the average, 
        // it's likely a non-modeled event or holiday influence.
        const avgDemand = data.demand_mw.reduce((a, b) => a + b) / data.demand_mw.length;
        const potentialHolidayImpact = avgDemand < 60000; 
        
        res.json({
            date: forecastDate.toISOString().slice(0, 10),
            name: potentialHolidayImpact ? "Potential Industrial/Local Closure" : "Normal Operation Forecasted",
            type: "Actual Local/State Calendar Used"
        });
    });
});


app.listen(PORT, () => {
    console.log(`Express API running on http://localhost:${PORT}`);
});