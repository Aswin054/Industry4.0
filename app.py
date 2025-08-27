
import streamlit as st
import numpy as np
import pandas as pd
import time
import sqlite3
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI-Enabled Industry 4.0 Overhead Accumulator SCADA (Web)",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Core Models (ported from Tkinter app to web)
# =========================

class AIEnabledPIDMetrics:
    def __init__(self, threshold_warning=5, threshold_critical=10):
        self.threshold_warning = threshold_warning
        self.threshold_critical = threshold_critical
        self.error_history = []
        self.predictive_maintenance_flag = False
        self.anomaly_score = 0.0
        self.maintenance_countdown = 0

        self.scaler = StandardScaler()
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        self.model_trained = False
        self.training_data = []

        self.digital_twin_state = {
            'efficiency': 98.5,
            'energy_consumption': 0.0,
            'wear_level': 0.0,
            'vibration_pattern': 'normal',
            'thermal_signature': 'optimal'
        }

    def update_digital_twin(self, system_state, pump_commands, valve_commands):
        total_error = abs(system_state[4]) + abs(system_state[5])
        pump_usage = sum([abs(cmd) for cmd in pump_commands])
        valve_usage = sum([abs(cmd) for cmd in valve_commands])

        self.digital_twin_state['wear_level'] += (pump_usage + valve_usage) * 0.001
        self.digital_twin_state['energy_consumption'] += pump_usage * 0.1
        self.digital_twin_state['efficiency'] = max(90.0, 100.0 - total_error * 0.5)

        if total_error > 8:
            self.digital_twin_state['thermal_signature'] = 'elevated'
            self.digital_twin_state['vibration_pattern'] = 'irregular'
        elif total_error > 5:
            self.digital_twin_state['thermal_signature'] = 'moderate'
            self.digital_twin_state['vibration_pattern'] = 'slight_deviation'
        else:
            self.digital_twin_state['thermal_signature'] = 'optimal'
            self.digital_twin_state['vibration_pattern'] = 'normal'

    def train_anomaly_detector(self):
        if len(self.training_data) < 20:
            return False
        try:
            data_array = np.array(self.training_data)
            if data_array.shape[1] >= 4:
                scaled_data = self.scaler.fit_transform(data_array)
                self.anomaly_detector.fit(scaled_data)
                self.model_trained = True
                return True
        except Exception:
            return False
        return False

    def detect_anomalies(self, error_tank1, error_tank2, error_flow1, error_flow2):
        current_data = [abs(error_tank1), abs(error_tank2), abs(error_flow1), abs(error_flow2)]
        if len(self.training_data) < 100:
            self.training_data.append(current_data)
        if not self.model_trained and len(self.training_data) >= 20:
            self.train_anomaly_detector()

        if self.model_trained:
            try:
                scaled_data = self.scaler.transform([current_data])
                self.anomaly_score = float(self.anomaly_detector.decision_function(scaled_data)[0])
                is_anomaly = self.anomaly_detector.predict(scaled_data)[0] == -1
                if is_anomaly:
                    return "Anomaly Detected", True
            except Exception:
                pass
        return "Normal", False

    def predictive_maintenance_analysis(self, error_tank1, error_tank2, error_flow1, error_flow2):
        errors = np.array([abs(error_tank1), abs(error_tank2), abs(error_flow1), abs(error_flow2)])
        avg_error = float(np.mean(errors))
        max_error = float(np.max(errors))

        self.error_history.append(avg_error)
        if len(self.error_history) > 100:
            self.error_history = self.error_history[-50:]

        maintenance_score = 0.0
        if len(self.error_history) >= 5:
            recent_trend = float(np.polyfit(range(5), self.error_history[-5:], 1)[0])
            if len(self.error_history) >= 15:
                medium_trend = float(np.polyfit(range(15), self.error_history[-15:], 1)[0])
                maintenance_score += medium_trend * 30
            recent_std = float(np.std(self.error_history[-10:])) if len(self.error_history) >= 10 else 0.0
            maintenance_score += recent_std * 10
            maintenance_score += recent_trend * 50

        maintenance_score += avg_error * 2
        maintenance_score += max_error

        if maintenance_score > 15 or max_error > self.threshold_critical:
            self.predictive_maintenance_flag = True
            self.maintenance_countdown = max(0, 50 - int(maintenance_score))
            recommendation = "Immediate Maintenance Required"
            priority = "Critical"
        elif maintenance_score > 8 or avg_error > self.threshold_warning * 0.8:
            self.predictive_maintenance_flag = True
            self.maintenance_countdown = max(10, 100 - int(maintenance_score * 2))
            recommendation = "Schedule Maintenance Soon"
            priority = "Medium"
        elif maintenance_score > 4:
            self.predictive_maintenance_flag = False
            self.maintenance_countdown = max(50, 200 - int(maintenance_score * 5))
            recommendation = "Monitor Closely"
            priority = "Low"
        else:
            self.predictive_maintenance_flag = False
            self.maintenance_countdown = 0
            recommendation = "System Optimal"
            priority = "None"

        if avg_error >= self.threshold_critical:
            classification = 'Critical'
        elif avg_error >= self.threshold_warning:
            classification = 'Warning'
        else:
            classification = 'Normal'

        ai_insights = self.generate_ai_insights(errors, maintenance_score)

        return {
            'classification': classification,
            'predictive_maintenance': self.predictive_maintenance_flag,
            'maintenance_countdown': self.maintenance_countdown,
            'recommendation': recommendation,
            'priority': priority,
            'anomaly_score': self.anomaly_score,
            'maintenance_score': float(maintenance_score),
            'ai_insights': ai_insights,
            'digital_twin_state': self.digital_twin_state.copy()
        }

    def generate_ai_insights(self, errors, maintenance_score):
        insights = []
        if errors[0] > errors[1] * 1.5:
            insights.append("Tank 1 showing higher instability - check pump efficiency")
        elif errors[1] > errors[0] * 1.5:
            insights.append("Tank 2 control issues detected - verify sensor calibration")
        if errors[2] > 8 or errors[3] > 8:
            insights.append("Flow control deviation detected - inspect valve actuators")
        if len(self.error_history) >= 10:
            recent_pattern = float(np.std(self.error_history[-10:]))
            if recent_pattern > 3:
                insights.append("High system volatility - consider PID retuning")
            elif recent_pattern < 0.5:
                insights.append("System showing excellent stability")
        if maintenance_score > 12:
            insights.append("Preventive maintenance recommended within 48 hours")
        elif maintenance_score > 8:
            insights.append("Schedule routine inspection within next week")
        if float(np.mean(errors)) > 3:
            insights.append("AI suggests: Increase integral gain for faster settling")
        return insights[:3]

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.previous_error = 0.0
        self.integral = 0.0

    def compute(self, setpoint, measured_value, dt=1.0):
        error = setpoint - measured_value
        self.integral += error * dt
        derivative = (error - self.previous_error) / dt
        self.previous_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return float(np.clip(output, -100, 100))

class OverheadAccumulatorEnv:
    def __init__(self):
        self.setpoints = np.array([50.0, 30.0, 40.0, 20.0])
        self.state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.max_steps_per_hour = 200
        self.current_step = 0
        self.tank_capacity = 100.0
        self.leak_rate = 0.1

    def reset(self):
        self.state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.current_step = 0
        return self.state

    def step(self, action):
        pump1, pump2, valve1, valve2 = action
        setpoint_tank1, setpoint_tank2, setpoint_flow1, setpoint_flow2 = self.setpoints

        measured_tank1 = np.clip(self.state[0] + pump1 - valve1 - self.leak_rate, 0, self.tank_capacity)
        measured_tank2 = np.clip(self.state[1] + pump2 - valve2 - self.leak_rate, 0, self.tank_capacity)
        measured_flow1 = np.clip(self.state[2] + valve1 * 0.8, 0, 100.0)
        measured_flow2 = np.clip(self.state[3] + valve2 * 0.8, 0, 100.0)

        measured_tank1 += np.random.normal(0, 0.1)
        measured_tank2 += np.random.normal(0, 0.1)
        measured_flow1 += np.random.normal(0, 0.05)
        measured_flow2 += np.random.normal(0, 0.05)

        error_tank1 = setpoint_tank1 - measured_tank1
        error_tank2 = setpoint_tank2 - measured_tank2
        error_flow1 = setpoint_flow1 - measured_flow1
        error_flow2 = setpoint_flow2 - measured_flow2

        reward = -(abs(error_tank1) + abs(error_tank2) + abs(error_flow1) + abs(error_flow2))

        self.state = np.array([measured_tank1, measured_tank2, measured_flow1, measured_flow2, error_tank1, error_tank2])
        self.current_step += 1
        done = self.current_step >= self.max_steps_per_hour
        return self.state, reward, done, {}

class DataLogger:
    def __init__(self, db_name="scada_data.db"):
        self.db_name = db_name
        self.init_database()

    def init_database(self):
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS scada_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            tank1_measured REAL,
            tank1_setpoint REAL,
            tank2_measured REAL,
            tank2_setpoint REAL,
            flow1_measured REAL,
            flow1_setpoint REAL,
            flow2_measured REAL,
            flow2_setpoint REAL,
            kp REAL,
            ki REAL,
            kd REAL,
            accuracy REAL,
            alarm_status TEXT,
            ai_classification TEXT,
            predictive_maintenance BOOLEAN,
            anomaly_score REAL,
            maintenance_score REAL
        )''')
        conn.commit()
        conn.close()

    def log_data(self, data):
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        cursor.execute('''INSERT INTO scada_logs 
            (timestamp, tank1_measured, tank1_setpoint, tank2_measured, tank2_setpoint,
             flow1_measured, flow1_setpoint, flow2_measured, flow2_setpoint,
             kp, ki, kd, accuracy, alarm_status, ai_classification, 
             predictive_maintenance, anomaly_score, maintenance_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', data)
        conn.commit()
        conn.close()

    def to_dataframe(self):
        conn = sqlite3.connect(self.db_name)
        df = pd.read_sql_query("SELECT * FROM scada_logs", conn)
        conn.close()
        return df

# =========================
# Helpers
# =========================

def init_session_state():
    defaults = dict(
        env=OverheadAccumulatorEnv(),
        pid_tank1=PIDController(0.8, 0.2, 0.1),
        pid_tank2=PIDController(0.8, 0.2, 0.1),
        pid_flow1=PIDController(0.8, 0.2, 0.1),
        pid_flow2=PIDController(0.8, 0.2, 0.1),
        ai=AIEnabledPIDMetrics(),
        logger=DataLogger(),
        running=False,
        time_steps=[],
        measured_tank1=[], measured_tank2=[],
        measured_flow1=[], measured_flow2=[],
        setpoints_tank1=[], setpoints_tank2=[],
        setpoints_flow1=[], setpoints_flow2=[],
        error_tank1_list=[], error_tank2_list=[],
        error_flow1_list=[], error_flow2_list=[],
        accuracy_list=[], ai_predictions=[],
        anomaly_scores=[], maintenance_scores=[],
        insights_log=[]
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def reset_data():
    keys = ["time_steps","measured_tank1","measured_tank2","measured_flow1","measured_flow2",
            "setpoints_tank1","setpoints_tank2","setpoints_flow1","setpoints_flow2",
            "error_tank1_list","error_tank2_list","error_flow1_list","error_flow2_list",
            "accuracy_list","ai_predictions","anomaly_scores","maintenance_scores","insights_log"]
    for k in keys:
        st.session_state[k] = []

def accuracy_from_errors(e1,e2,e3,e4, sp_sum):
    total_error = abs(e1)+abs(e2)+abs(e3)+abs(e4)
    return max(0.0, 100.0 - (total_error / sp_sum) * 100.0) if sp_sum > 0 else 0.0

def kpi_card(label, value, help_text=None):
    with st.container(border=True):
        st.markdown(f"**{label}**")
        st.markdown(f"<div style='font-size: 26px; font-weight:700'>{value}</div>", unsafe_allow_html=True)
        if help_text:
            st.caption(help_text)

def status_badge(text, color):
    st.markdown(f"<span style='padding:4px 8px;border-radius:8px;background:{color};color:white;font-weight:600'>{text}</span>", unsafe_allow_html=True)

# =========================
# Sidebar Controls
# =========================

init_session_state()

st.sidebar.header("PID Parameters")
kp = st.sidebar.slider("Kp", 0.0, 2.0, 0.8, 0.01)
ki = st.sidebar.slider("Ki", 0.0, 2.0, 0.2, 0.01)
kd = st.sidebar.slider("Kd", 0.0, 2.0, 0.1, 0.01)

st.sidebar.header("Setpoints")
sp_t1 = st.sidebar.number_input("Tank 1 Level Setpoint", 0.0, 100.0, 50.0, 0.1)
sp_t2 = st.sidebar.number_input("Tank 2 Level Setpoint", 0.0, 100.0, 30.0, 0.1)
sp_f1 = st.sidebar.number_input("Flow 1 Setpoint", 0.0, 100.0, 40.0, 0.1)
sp_f2 = st.sidebar.number_input("Flow 2 Setpoint", 0.0, 100.0, 20.0, 0.1)

st.sidebar.header("Manual Override")
manual_mode = st.sidebar.checkbox("Enable Manual Mode", value=False)
manual_p1 = st.sidebar.slider("Manual Pump 1", -50.0, 50.0, 0.0, 1.0)
manual_p2 = st.sidebar.slider("Manual Pump 2", -50.0, 50.0, 0.0, 1.0)

st.sidebar.header("Simulation")
steps_to_run = st.sidebar.number_input("Steps per Run", 1, 1000, 200, 1)
delay_ms = st.sidebar.slider("UI Delay per Step (ms)", 0, 200, 10, 5)
st.sidebar.caption("Lower delay for faster runs on Render.")

col_btn1, col_btn2, col_btn3 = st.sidebar.columns(3)
start_clicked = col_btn1.button("Start")
stop_clicked = col_btn2.button("Stop")
reset_clicked = col_btn3.button("Reset")

if start_clicked:
    st.session_state.running = True
elif stop_clicked:
    st.session_state.running = False
elif reset_clicked:
    st.session_state.env.reset()
    reset_data()
    st.session_state.ai = AIEnabledPIDMetrics()

# apply PID params + setpoints
for pid in [st.session_state.pid_tank1, st.session_state.pid_tank2, st.session_state.pid_flow1, st.session_state.pid_flow2]:
    pid.kp, pid.ki, pid.kd = kp, ki, kd
st.session_state.env.setpoints = np.array([sp_t1, sp_t2, sp_f1, sp_f2])

# =========================
# Tabs
# =========================
tab1, tab2, tab3, tab4 = st.tabs(["Control Panel", "Analytics Dashboard", "Data Management", "AI Dashboard"])

# Placeholders for live charts
with tab1:
    st.subheader("Real-time Control & Measurements")
    row1 = st.columns(2)
    row2 = st.columns(2)
    charts = {
        "t1": row1[0].empty(),
        "t2": row1[1].empty(),
        "f1": row2[0].empty(),
        "f2": row2[1].empty(),
    }
    err_placeholder = st.empty()
    perf_placeholder = st.empty()

# =========================
# Simulation loop (runs instantly for 'steps_to_run' if running)
# =========================
if st.session_state.running:
    for _ in range(int(steps_to_run)):
        env = st.session_state.env
        if manual_mode:
            action = [manual_p1, manual_p2, 0, 0]
        else:
            a1 = st.session_state.pid_tank1.compute(sp_t1, env.state[0])
            a2 = st.session_state.pid_tank2.compute(sp_t2, env.state[1])
            a3 = st.session_state.pid_flow1.compute(sp_f1, env.state[2])
            a4 = st.session_state.pid_flow2.compute(sp_f2, env.state[3])
            action = [a1, a2, a3, a4]

        state, reward, done, _ = env.step(action)
        error_flow1 = sp_f1 - state[2]
        error_flow2 = sp_f2 - state[3]

        ai = st.session_state.ai
        ai_results = ai.predictive_maintenance_analysis(state[4], state[5], error_flow1, error_flow2)
        ai.update_digital_twin(state, action[:2], action[2:])
        ai.detect_anomalies(state[4], state[5], error_flow1, error_flow2)

        st.session_state.time_steps.append(env.current_step)
        st.session_state.measured_tank1.append(state[0])
        st.session_state.measured_tank2.append(state[1])
        st.session_state.measured_flow1.append(state[2])
        st.session_state.measured_flow2.append(state[3])
        st.session_state.setpoints_tank1.append(sp_t1)
        st.session_state.setpoints_tank2.append(sp_t2)
        st.session_state.setpoints_flow1.append(sp_f1)
        st.session_state.setpoints_flow2.append(sp_f2)
        st.session_state.error_tank1_list.append(state[4])
        st.session_state.error_tank2_list.append(state[5])
        st.session_state.error_flow1_list.append(error_flow1)
        st.session_state.error_flow2_list.append(error_flow2)
        st.session_state.ai_predictions.append(ai_results['classification'])
        st.session_state.anomaly_scores.append(ai_results['anomaly_score'])
        st.session_state.maintenance_scores.append(ai_results['maintenance_score'])

        acc = accuracy_from_errors(state[4], state[5], error_flow1, error_flow2, sp_t1+sp_t2+sp_f1+sp_f2)
        st.session_state.accuracy_list.append(acc)

        # Log one out of every 5 steps for size control
        if env.current_step % 5 == 0:
            timestamp = datetime.now().isoformat()
            data = (
                timestamp,
                float(state[0]), float(sp_t1),
                float(state[1]), float(sp_t2),
                float(state[2]), float(sp_f1),
                float(state[3]), float(sp_f2),
                float(kp), float(ki), float(kd),
                float(acc), ai_results['classification'],
                ai_results['classification'],
                bool(ai_results['predictive_maintenance']),
                float(ai_results['anomaly_score']),
                float(ai_results['maintenance_score']),
            )
            try:
                st.session_state.logger.log_data(data)
            except Exception:
                pass

        if done:
            st.session_state.running = False
            break

        if delay_ms > 0:
            time.sleep(delay_ms/1000.0)

# =========================
# Draw charts
# =========================
def line_plot(x, ys, labels, title, yaxis_title, y_range=None):
    fig = go.Figure()
    for y, name in zip(ys, labels):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name))
    fig.update_layout(title=title, xaxis_title="Step", yaxis_title=yaxis_title, height=300, margin=dict(l=10,r=10,t=40,b=10), legend=dict(orientation="h"))
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig

if st.session_state.time_steps:
    with tab1:
        charts["t1"].plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.measured_tank1, st.session_state.setpoints_tank1],
                      ["Measured", "Setpoint"],
                      "Tank 1 Level Control", "Level (%)", y_range=[0,100]),
            use_container_width=True
        )
        charts["t2"].plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.measured_tank2, st.session_state.setpoints_tank2],
                      ["Measured", "Setpoint"],
                      "Tank 2 Level Control", "Level (%)", y_range=[0,100]),
            use_container_width=True
        )
        charts["f1"].plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.measured_flow1, st.session_state.setpoints_flow1],
                      ["Measured", "Setpoint"],
                      "Flow 1 Control", "Flow Rate (L/min)"),
            use_container_width=True
        )
        charts["f2"].plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.measured_flow2, st.session_state.setpoints_flow2],
                      ["Measured", "Setpoint"],
                      "Flow 2 Control", "Flow Rate (L/min)"),
            use_container_width=True
        )

        err_placeholder.plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.error_tank1_list, st.session_state.error_tank2_list, st.session_state.error_flow1_list, st.session_state.error_flow2_list],
                      ["Tank1 Err","Tank2 Err","Flow1 Err","Flow2 Err"],
                      "System Error Analysis", "Error Magnitude"),
            use_container_width=True
        )

        # Accuracy + normalized scores
        anom_norm = [ (s + 1) * 50 for s in st.session_state.anomaly_scores] if st.session_state.anomaly_scores else []
        maint_scaled = [ min(100, s*5) for s in st.session_state.maintenance_scores] if st.session_state.maintenance_scores else []

        perf_placeholder.plotly_chart(
            line_plot(st.session_state.time_steps,
                      [st.session_state.accuracy_list, anom_norm, maint_scaled],
                      ["System Accuracy","Anomaly Score (norm)","Maintenance Score (scaled)"],
                      "AI Performance Metrics", "Score (%)", y_range=[0,100]),
            use_container_width=True
        )

# =========================
# Analytics Dashboard
# =========================
with tab2:
    st.subheader("Key Performance Indicators (KPIs)")
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    eff = st.session_state.ai.digital_twin_state.get("efficiency", 98.5)
    kpi_card("System Efficiency", f"{eff:.1f}%")
    kpi_card("Energy Consumption", f"{st.session_state.ai.digital_twin_state.get('energy_consumption',0.0):.1f} kWh")
    kpi_card("Uptime", "99.2%")
    kpi_card("Maintenance Score", "Excellent")
    kpi_card("Safety Index", "Green")
    kpi_card("AI Accuracy (proxy)", f"{(np.mean(st.session_state.accuracy_list) if st.session_state.accuracy_list else 0):.1f}%")

    st.subheader("Historical Data (from SQLite)")
    df = st.session_state.logger.to_dataframe()
    st.dataframe(df.tail(200), use_container_width=True, height=300)

# =========================
# Data Management
# =========================
with tab3:
    st.subheader("Export")
    if st.button("Export CSV"):
        df = st.session_state.logger.to_dataframe()
        st.download_button("Download scada_logs.csv", df.to_csv(index=False).encode(), "scada_logs.csv", mime="text/csv")
    if st.button("Export JSON"):
        export = {
            "export_time": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "system_config": {
                "kp": kp, "ki": ki, "kd": kd,
                "ai_enabled": True,
                "setpoints": {"tank1": sp_t1, "tank2": sp_t2, "flow1": sp_f1, "flow2": sp_f2}
            },
            "time_series_data": {
                "time_steps": st.session_state.time_steps,
                "measured_tank1": st.session_state.measured_tank1,
                "measured_tank2": st.session_state.measured_tank2,
                "measured_flow1": st.session_state.measured_flow1,
                "measured_flow2": st.session_state.measured_flow2,
                "accuracy": st.session_state.accuracy_list,
                "ai_predictions": st.session_state.ai_predictions,
                "anomaly_scores": st.session_state.anomaly_scores,
                "maintenance_scores": st.session_state.maintenance_scores
            }
        }
        import json
        st.download_button("Download scada_export.json", json.dumps(export).encode(), "scada_export.json", mime="application/json")

# =========================
# AI Dashboard
# =========================
with tab4:
    st.subheader("AI-Enabled PID Metrics & Predictive Maintenance")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("System Status", (st.session_state.ai_predictions[-1] if st.session_state.ai_predictions else "Initializing"))
    if st.session_state.ai.predictive_maintenance_flag:
        c2.metric("Maintenance", f"Due in {st.session_state.ai.maintenance_countdown} steps")
    else:
        c2.metric("Maintenance", "OK")
    c3.metric("Anomaly Score", f"{st.session_state.ai.anomaly_score:.3f}")
    c4.metric("AI Efficiency", f"{st.session_state.ai.digital_twin_state.get('efficiency',98.5):.1f}%")

    st.markdown("### Digital Twin Status")
    d1,d2,d3 = st.columns(3)
    d1.metric("Wear Level", f"{st.session_state.ai.digital_twin_state.get('wear_level',0.0):.2f}%")
    d2.metric("Thermal", st.session_state.ai.digital_twin_state.get('thermal_signature','optimal').title())
    d3.metric("Vibration", st.session_state.ai.digital_twin_state.get('vibration_pattern','normal').replace('_',' ').title())

    st.markdown("### AI Insights")
    for insight in (st.session_state.ai.generate_ai_insights(
            np.array([abs(st.session_state.error_tank1_list[-1]) if st.session_state.error_tank1_list else 0,
                      abs(st.session_state.error_tank2_list[-1]) if st.session_state.error_tank2_list else 0,
                      abs(st.session_state.error_flow1_list[-1]) if st.session_state.error_flow1_list else 0,
                      abs(st.session_state.error_flow2_list[-1]) if st.session_state.error_flow2_list else 0]),
            st.session_state.ai.maintenance_score if hasattr(st.session_state.ai, 'maintenance_score') else 0.0
        ) if st.session_state.time_steps else []):
        st.write(f"- {insight}")

st.caption("Web version ported from the original desktop app. Use the sidebar to configure PID and run the simulation.")
