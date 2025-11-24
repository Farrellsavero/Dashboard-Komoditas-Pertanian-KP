from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
import json

app = Flask(__name__)

class FuzzyTimeSeriesAnalysis:
    def __init__(self, data, intervals=7):
        self.data = data
        self.intervals = intervals
        self.universe_min = min(data)
        self.universe_max = max(data)
        self.universe_range = self.universe_max - self.universe_min
        self.interval_length = self.universe_range / intervals
        
    def fuzzify(self, value):
        """Convert crisp value to fuzzy set"""
        interval = int((value - self.universe_min) / self.interval_length)
        if interval >= self.intervals:
            interval = self.intervals - 1
        return f"A{interval + 1}"
    
    def create_fuzzy_rules(self):
        """Create fuzzy logical relationships"""
        fuzzy_series = [self.fuzzify(val) for val in self.data]
        rules = {}
        
        for i in range(len(fuzzy_series) - 1):
            current_state = fuzzy_series[i]
            next_state = fuzzy_series[i + 1]
            
            if current_state not in rules:
                rules[current_state] = []
            rules[current_state].append(next_state)
        
        return rules, fuzzy_series
    
    def defuzzify(self, fuzzy_state):
        """Convert fuzzy state back to crisp value"""
        interval_num = int(fuzzy_state[1:]) - 1
        return self.universe_min + (interval_num * self.interval_length) + (self.interval_length / 2)
    
    def forecast(self, steps=5):
        """Forecast future values"""
        rules, fuzzy_series = self.create_fuzzy_rules()
        forecasts = []
        current_state = fuzzy_series[-1]
        
        for _ in range(steps):
            if current_state in rules:
                # Use most frequent next state
                next_states = rules[current_state]
                next_state = max(set(next_states), key=next_states.count)
            else:
                # If no rule exists, use current state
                next_state = current_state
            
            forecast_value = self.defuzzify(next_state)
            forecasts.append(forecast_value)
            current_state = next_state
        
        return forecasts

def load_data():
    """Load commodity data"""
    data = {
        'Tahun': [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024],
        'Harga Rp/Kg Pertahun Kopi Arabica': [14217, 15672, 16406, 15884, 17510, 19135, 19813, 24082, 25305, 22611, 20404, 20141, 21715, 25718, 96000],
        'Harga Rp/Kg Pertahun Kakao Fermentasi': [18534, 19259, 18184, 19014, 23336, 23280, 21680, 20944, 20741, 21036, 22026, 37361, 37361, 37361, 37361],
        'Harga Rp/Kg Pertahun Tebu dan Gula': [6350, 20800, 11960, 12540, 11780, 12570, 14517, 13457, 12395, 12613, 14863, 13296, 11500, 12500, 14500],
        'Harga Rp/Kg Pertahun Tembakau': [11000, 40000, 35000, 35000, 31333, 30875, 31071, 100000, 40000, 64365, 22720, 25375, 77319, 42500, 65000]
    }
    return pd.DataFrame(data)

def calculate_statistics(df):
    """Calculate summary statistics"""
    stats = {}
    commodities = ['Kopi Arabica', 'Kakao Fermentasi', 'Tebu dan Gula', 'Tembakau']
    columns = [
        'Harga Rp/Kg Pertahun Kopi Arabica',
        'Harga Rp/Kg Pertahun Kakao Fermentasi', 
        'Harga Rp/Kg Pertahun Tebu dan Gula',
        'Harga Rp/Kg Pertahun Tembakau'
    ]
    
    for i, (name, col) in enumerate(zip(commodities, columns)):
        min_price = df[col].min()
        max_price = df[col].max()
        avg_price = df[col].mean()
        latest_price = df[col].iloc[-1]
        first_price = df[col].iloc[0]
        growth = ((latest_price - first_price) / first_price) * 100
        
        stats[name] = {
            'min': min_price,
            'max': max_price,
            'avg': avg_price,
            'latest': latest_price,
            'growth': growth
        }
    
    return stats

def calculate_inflation(df):
    """Calculate inflation rates"""
    inflation_data = {}
    columns = [
        'Harga Rp/Kg Pertahun Kopi Arabica',
        'Harga Rp/Kg Pertahun Kakao Fermentasi', 
        'Harga Rp/Kg Pertahun Tebu dan Gula',
        'Harga Rp/Kg Pertahun Tembakau'
    ]
    
    for col in columns:
        inflation = df[col].pct_change().fillna(0) * 100
        inflation_data[col] = inflation.tolist()
    
    return inflation_data

def perform_fuzzy_analysis():
    """Perform fuzzy time series analysis for all commodities"""
    df = load_data()
    results = {}
    
    commodities = {
        'Kopi Arabica': 'Harga Rp/Kg Pertahun Kopi Arabica',
        'Kakao Fermentasi': 'Harga Rp/Kg Pertahun Kakao Fermentasi',
        'Tebu dan Gula': 'Harga Rp/Kg Pertahun Tebu dan Gula',
        'Tembakau': 'Harga Rp/Kg Pertahun Tembakau'
    }
    
    for name, col in commodities.items():
        data = df[col].values
        fts = FuzzyTimeSeriesAnalysis(data)
        forecasts = fts.forecast(5)
        
        results[name] = {
            'historical': data.tolist(),
            'forecasts': forecasts,
            'forecast_years': [2025, 2026, 2027, 2028, 2029]
        }
    
    return results

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/data')
def get_data():
    df = load_data()
    return jsonify({
        'years': df['Tahun'].tolist(),
        'kopi': df['Harga Rp/Kg Pertahun Kopi Arabica'].tolist(),
        'kakao': df['Harga Rp/Kg Pertahun Kakao Fermentasi'].tolist(),
        'tebu': df['Harga Rp/Kg Pertahun Tebu dan Gula'].tolist(),
        'tembakau': df['Harga Rp/Kg Pertahun Tembakau'].tolist()
    })

@app.route('/api/statistics')
def get_statistics():
    df = load_data()
    stats = calculate_statistics(df)
    return jsonify(stats)

@app.route('/api/inflation')
def get_inflation():
    df = load_data()
    inflation = calculate_inflation(df)
    return jsonify({
        'years': df['Tahun'].tolist()[1:],  # Skip first year for inflation calculation
        'data': inflation
    })

@app.route('/api/fuzzy-analysis')
def get_fuzzy_analysis():
    results = perform_fuzzy_analysis()
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)