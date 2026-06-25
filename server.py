from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='.')
CORS(app)

# ============================================================
# Load Model
# ============================================================
with open('fire_detection_models.pkl', 'rb') as f:
    model_data = pickle.load(f)

scaler                = model_data['scaler']
isolation_forest      = model_data['isolation_forest']
kmeans                = model_data['kmeans']
feature_columns       = model_data['feature_columns']
params                = model_data['params']
temp_signal_model     = np.array(model_data['temp_signal_model'])
temp_volatility_model = np.array(model_data['temp_volatility_model'])
training_temps        = np.array(model_data['training_temps'])   

T_ref  = params['T_ref']
V_ref  = params['V_ref']
alpha  = params['alpha']
beta   = params['beta']
gamma  = params['gamma']

# ============================================================
# Core Functions
# ============================================================
def _predict_signal(temp):
    return np.polyval(temp_signal_model, temp)

def _predict_volatility(temp):
    return max(0, np.polyval(temp_volatility_model, temp))

def _calculate_fire_risk(temp, signal=None):
    if signal is None:
        signal = _predict_signal(temp)
    volatility        = _predict_volatility(temp)
    temp_factor       = np.exp(alpha * (temp - T_ref))
    signal_anomaly    = abs(signal - V_ref) / V_ref
    volatility_factor = volatility / (V_ref + 0.001)
    return temp_factor * (1 + beta * signal_anomaly) * (1 + gamma * volatility_factor)

# ============================================================
# Dynamic Thresholds 
# ============================================================
def _compute_dynamic_thresholds(training_temps):
    risk_scores = [_calculate_fire_risk(t) for t in training_temps]
    th = {
        'moderate': float(np.percentile(risk_scores, 60)),
        'high':     float(np.percentile(risk_scores, 80)),
        'critical': float(np.percentile(risk_scores, 92)),
    }
    return th

thresholds = _compute_dynamic_thresholds(training_temps)

# ============================================================
# Feature Generation
# ============================================================
def _generate_features(temp, signal=None, prev_signal=None, prev_temp=None):
    if signal is None:
        signal = _predict_signal(temp)
    volatility      = _predict_volatility(temp)
    fire_risk       = _calculate_fire_risk(temp, signal)
    signal_diff_abs = abs(signal - prev_signal) if prev_signal is not None else 0.0
    temp_diff       = (temp - prev_temp)         if prev_temp   is not None else 0.0

    return {
        'signal':                  signal,
        'temp':                    temp,
        'signal_smoothed':         signal,
        'signal_diff_abs':         signal_diff_abs,
        'temp_diff':               temp_diff,
        'signal_rolling_mean_10':  signal,
        'signal_rolling_mean_25':  signal,
        'signal_rolling_mean_50':  signal,
        'signal_rolling_std_10':   volatility,
        'signal_rolling_std_25':   volatility,
        'signal_rolling_std_50':   volatility,
        'signal_temp_ratio':       signal / (temp + 1),
        'signal_squared':          signal ** 2,
        'temp_squared':            temp ** 2,
        'signal_temp_interaction': signal * temp,
        'temp_factor':             np.exp(alpha * (temp - T_ref)),
        'signal_anomaly':          abs(signal - V_ref) / V_ref,
        'volatility_factor':       volatility / (V_ref + 0.001),
        'fire_risk_score':         fire_risk,
    }

def predict(temp, signal=None, prev_signal=None, prev_temp=None):
    features       = _generate_features(temp, signal, prev_signal, prev_temp)
    feature_array  = np.array([[features[col] for col in feature_columns]])
    feature_scaled = scaler.transform(feature_array)

    iso_pred  = isolation_forest.predict(feature_scaled)[0]
    iso_score = isolation_forest.decision_function(feature_scaled)[0]
    cluster   = kmeans.predict(feature_scaled)[0]

    score            = features['fire_risk_score']
    crit_val         = thresholds['critical']
    fire_probability = min((score / crit_val) * 100, 100) if crit_val > 0 else 100.0

    # Risk level
    risk_level = "LOW"
    if   score > thresholds['critical']: risk_level = "CRITICAL"
    elif score > thresholds['high']:     risk_level = "HIGH"
    elif score > thresholds['moderate']: risk_level = "MODERATE"

    # Anomaly elevation
    is_anomaly = (iso_pred == -1)
    if risk_level == "MODERATE" and is_anomaly:
        risk_level = "HIGH (AI Elevated)"
    if risk_level in ("HIGH", "CRITICAL") and is_anomaly:
        risk_level = "CONFIRMED FIRE THREAT"

    return {
        'temperature':      temp,
        'predicted_signal': round(float(features['signal']), 4),
        'fire_risk_score':  round(float(score), 4),
        'fire_probability': round(float(fire_probability), 2),
        'risk_level':       risk_level,
        'cluster':          int(cluster),
        'is_anomaly':       bool(is_anomaly),
        'anomaly_score':    round(float(iso_score), 4),
    }

# ============================================================
# Routes
# ============================================================
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    data      = request.json
    temp      = float(data.get('temperature', 30))
    signal    = data.get('signal')
    prev_sig  = data.get('prev_signal')
    prev_temp = data.get('prev_temp')
    if signal    is not None: signal    = float(signal)
    if prev_sig  is not None: prev_sig  = float(prev_sig)
    if prev_temp is not None: prev_temp = float(prev_temp)
    result = predict(temp, signal, prev_sig, prev_temp)
    return jsonify(result)

@app.route('/probability_curve', methods=['GET'])
def probability_curve():
    temps  = np.linspace(0, 150, 120).tolist()
    probs  = [predict(t)['fire_probability'] for t in temps]
    scores = [predict(t)['fire_risk_score']  for t in temps]
    return jsonify({'temps': temps, 'probabilities': probs, 'risk_scores': scores})

if __name__ == '__main__':
    print("\n✅ SENTINEL server starting...")
    print(f"   Params     → α={alpha:.4f} | β={beta:.4f} | γ={gamma:.4f}")
    print(f"   V_ref={V_ref:.3f}V | T_ref={T_ref}°C")
    print(f"   Thresholds → Moderate>{thresholds['moderate']:.3f} | High>{thresholds['high']:.3f} | Critical>{thresholds['critical']:.3f}")
    print("   Open http://localhost:5000 in your browser\n")
    app.run(debug=True, port=5000)