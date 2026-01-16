import os
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
import time
import hashlib

# ===================== CONFIG =====================
st.set_page_config(
    page_title="⚡ Real-Time Theft Detection",
    layout="wide",
    initial_sidebar_state="collapsed"
)

OUT_DIR = r"D:\newproject\out"
ALERTS_FILE = os.path.join(OUT_DIR, "realtime_alerts.csv")
METER_SCORES_FILE = os.path.join(OUT_DIR, "realtime_meter_scores.csv")
TLID_LOSS_FILE = os.path.join(OUT_DIR, "realtime_tlid_loss.csv")
SUMMARY_FILE = os.path.join(OUT_DIR, "detection_summary.txt")

# ===================== STYLING =====================
st.markdown("""
<style>
    .main {padding: 0.5rem 1rem;}
    .stAlert {font-size: 1.1rem; font-weight: 600;}
    
    .alert-critical {
        background: linear-gradient(135deg, #d32f2f 0%, #c62828 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
        font-size: 1.3rem;
        font-weight: bold;
        box-shadow: 0 8px 16px rgba(211,47,47,0.4);
        animation: blink 1.5s infinite;
        border: 3px solid #ffeb3b;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #f57c00 0%, #ef6c00 100%);
        color: white;
        padding: 18px;
        border-radius: 10px;
        margin: 12px 0;
        font-size: 1.2rem;
        font-weight: bold;
        box-shadow: 0 6px 12px rgba(245,124,0,0.4);
        animation: pulse 2s infinite;
    }
    
    .alert-ok {
        background: linear-gradient(135deg, #388e3c 0%, #2e7d32 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 15px 0;
        font-size: 1.3rem;
        font-weight: bold;
        box-shadow: 0 4px 8px rgba(56,142,60,0.3);
    }
    
    @keyframes blink {
        0%, 50%, 100% {opacity: 1; transform: scale(1);}
        25%, 75% {opacity: 0.7; transform: scale(1.02);}
    }
    
    @keyframes pulse {
        0%, 100% {opacity: 1;}
        50% {opacity: 0.85;}
    }
    
    .metric-box {
        background: linear-gradient(135deg, #1e88e5 0%, #1565c0 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 6px 12px rgba(30,136,229,0.3);
        height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    
    .metric-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 10px 0;
    }
    
    .metric-label {
        font-size: 1.1rem;
        opacity: 0.95;
    }
    
    .live-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        background: #4caf50;
        border-radius: 50%;
        animation: pulse 1.5s infinite;
        margin-right: 8px;
    }
    
    h1 {
        color: #1e88e5;
        text-align: center;
        font-size: 2.5rem;
        margin-bottom: 10px;
    }
    
    .status-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        margin: 5px;
    }
    
    .badge-critical {
        background: #f44336;
        color: white;
    }
    
    .badge-warning {
        background: #ff9800;
        color: white;
    }
    
    .badge-ok {
        background: #4caf50;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ===================== SESSION STATE =====================
if 'last_alert_count' not in st.session_state:
    st.session_state.last_alert_count = 0
if 'last_file_hash' not in st.session_state:
    st.session_state.last_file_hash = ""
if 'new_alert_flag' not in st.session_state:
    st.session_state.new_alert_flag = False

# ===================== DATA LOADING =====================
def get_file_hash(filepath):
    """Get file hash to detect changes"""
    if not os.path.exists(filepath):
        return ""
    try:
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    except:
        return ""

def load_csv_realtime(path):
    """Load CSV with real-time change detection"""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if 'timestamp' in df.columns:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', errors='coerce')
            except:
                try:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], dayfirst=True, errors='coerce')
                except:
                    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df = df.dropna(subset=['timestamp'])
        return df
    except Exception as e:
        return pd.DataFrame()

def get_last_modified(path):
    if os.path.exists(path):
        return datetime.fromtimestamp(os.path.getmtime(path))
    return None

# ===================== MAIN APP =====================
def main():
    # Header with live indicator
    st.markdown("""
    <h1>
        <span class="live-indicator"></span>
        REAL-TIME ELECTRICITY THEFT DETECTION
    </h1>
    """, unsafe_allow_html=True)
    
    current_time = datetime.now()
    st.markdown(f"<p style='text-align:center; color:#666; font-size:1.1rem;'>🕐 {current_time.strftime('%Y-%m-%d %H:%M:%S')}</p>", unsafe_allow_html=True)
    
    # Auto-refresh control
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        refresh_interval = st.select_slider(
            "🔄 Refresh Speed",
            options=[1, 2, 3, 5],
            value=2,
            format_func=lambda x: f"{x}s"
        )
    
    st.markdown("---")
    
    # Load data
    alerts_df = load_csv_realtime(ALERTS_FILE)
    meter_df = load_csv_realtime(METER_SCORES_FILE)
    tlid_df = load_csv_realtime(TLID_LOSS_FILE)
    
    # Check for new alerts
    current_file_hash = get_file_hash(ALERTS_FILE)
    current_alert_count = len(alerts_df)
    
    if current_file_hash != st.session_state.last_file_hash:
        if current_alert_count > st.session_state.last_alert_count:
            st.session_state.new_alert_flag = True
        st.session_state.last_file_hash = current_file_hash
        st.session_state.last_alert_count = current_alert_count
    
    # ===================== KEY METRICS =====================
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_alerts = len(alerts_df) if not alerts_df.empty else 0
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-value">🚨 {total_alerts}</div>
            <div class="metric-label">Total Alerts</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        critical = len(alerts_df[alerts_df['risk'] >= 75]) if not alerts_df.empty and 'risk' in alerts_df.columns else 0
        st.markdown(f"""
        <div class="metric-box" style="background: linear-gradient(135deg, #f44336 0%, #c62828 100%);">
            <div class="metric-value">🔥 {critical}</div>
            <div class="metric-label">Critical Alerts</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        anomalies = int(meter_df['anomaly'].sum()) if not meter_df.empty and 'anomaly' in meter_df.columns else 0
        st.markdown(f"""
        <div class="metric-box" style="background: linear-gradient(135deg, #ff9800 0%, #f57c00 100%);">
            <div class="metric-value">⚠️ {anomalies}</div>
            <div class="metric-label">Anomalies</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        meters = meter_df['meter_id'].nunique() if not meter_df.empty else 0
        st.markdown(f"""
        <div class="metric-box" style="background: linear-gradient(135deg, #4caf50 0%, #388e3c 100%);">
            <div class="metric-value">📊 {meters}</div>
            <div class="metric-label">Meters Monitored</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ===================== REAL-TIME ALERT STATUS =====================
    st.markdown("## 🚨 SYSTEM STATUS")
    
    # Determine alert level
    alert_level = "OK"
    recent_alerts = pd.DataFrame()
    
    if not alerts_df.empty:
        # Get alerts from last 2 minutes
        cutoff_time = current_time - timedelta(minutes=2)
        if 'timestamp' in alerts_df.columns:
            recent_alerts = alerts_df[alerts_df['timestamp'] >= cutoff_time]
        
        if not recent_alerts.empty:
            max_risk = recent_alerts['risk'].max() if 'risk' in recent_alerts.columns else 0
            
            if max_risk >= 75 or len(recent_alerts) >= 3:
                alert_level = "CRITICAL"
            elif max_risk >= 60 or len(recent_alerts) >= 1:
                alert_level = "WARNING"
    
    # Display alert status
    if alert_level == "CRITICAL":
        st.markdown(f"""
        <div class="alert-critical">
            🚨🚨🚨 CRITICAL ALERT DETECTED! 🚨🚨🚨
            <br><br>
            <strong>{len(recent_alerts)} ACTIVE THREAT(S)</strong> detected in the last 2 minutes!
            <br>
            IMMEDIATE ACTION REQUIRED!
        </div>
        """, unsafe_allow_html=True)
        
        # Play sound notification (if browser supports)
        st.markdown("""
        <audio autoplay>
            <source src="data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+DyvmwhBSuBzvLZiTYGG2m98OScTgwOUKnh77RgGgU7k9n0ynUrBSh+zPDekkELEmC26OyrWBUIR5/g8rtpIQUrgs7y2Yk2Bhxqvv" type="audio/wav">
        </audio>
        """, unsafe_allow_html=True)
        
    elif alert_level == "WARNING":
        st.markdown(f"""
        <div class="alert-warning">
            ⚠️ WARNING: Suspicious Activity Detected ⚠️
            <br><br>
            <strong>{len(recent_alerts)} alert(s)</strong> detected in the last 2 minutes.
            <br>
            Review and investigate immediately.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="alert-ok">
            ✅ ALL SYSTEMS OPERATIONAL ✅
            <br><br>
            No threats detected. Monitoring {meters} meters in real-time.
        </div>
        """, unsafe_allow_html=True)
    
    # Display recent alerts if any
    if not recent_alerts.empty:
        st.markdown("### 🔴 ACTIVE ALERTS (Last 2 Minutes)")
        
        for idx, alert in recent_alerts.iterrows():
            alert_type = alert.get('type', 'ALERT')
            meter_id = alert.get('meter_id', 'N/A')
            tlid = alert.get('tlid', 'N/A')
            risk = alert.get('risk', 0)
            reason = alert.get('alert_reason', 'Unknown')
            timestamp = alert.get('timestamp', '')
            
            if risk >= 75:
                badge_class = "badge-critical"
                icon = "🔥"
            elif risk >= 60:
                badge_class = "badge-warning"
                icon = "⚠️"
            else:
                badge_class = "badge-ok"
                icon = "⚡"
            
            st.markdown(f"""
            <div style="background: #f5f5f5; padding: 15px; border-radius: 8px; margin: 10px 0; border-left: 5px solid {'#d32f2f' if risk >= 75 else '#f57c00'};">
                <span class="status-badge {badge_class}">{icon} {alert_type}</span>
                <br><br>
                <strong>Meter:</strong> {meter_id} | 
                <strong>TLID:</strong> {tlid} | 
                <strong>Risk:</strong> {risk} | 
                <strong>Time:</strong> {timestamp}
                <br>
                <strong>Reason:</strong> {reason}
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # ===================== ALL ALERTS TABLE =====================
    st.markdown("## 📋 ALL ALERTS HISTORY")
    
    if not alerts_df.empty:
        # Show total count
        st.info(f"📊 Total alerts in database: **{len(alerts_df)}**")
        
        display_cols = ['timestamp', 'type', 'meter_id', 'tlid', 'risk', 'alert_reason']
        display_cols = [col for col in display_cols if col in alerts_df.columns]
        
        recent = alerts_df[display_cols].sort_values('timestamp', ascending=False).head(50)
        
        def highlight_risk(row):
            if 'risk' in row.index:
                risk = row['risk']
                if risk >= 75:
                    return ['background-color: #ffcdd2; font-weight: bold;'] * len(row)
                elif risk >= 60:
                    return ['background-color: #ffe0b2;'] * len(row)
            return [''] * len(row)
        
        styled = recent.style.apply(highlight_risk, axis=1)
        st.dataframe(styled, use_container_width=True, height=400)
        
        # Download button
        csv = alerts_df.to_csv(index=False)
        st.download_button(
            "📥 Download All Alerts",
            data=csv,
            file_name=f"alerts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.success("✅ No alerts recorded yet. System is monitoring...")
    
    st.markdown("---")
    
    # ===================== HIGH RISK METERS =====================
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🔴 HIGH RISK METERS")
        
        if not meter_df.empty and 'risk' in meter_df.columns:
            high_risk = meter_df[meter_df['risk'] >= 60].groupby('meter_id').agg({
                'risk': 'mean',
                'anomaly': 'sum',
                'tlid': 'first'
            }).reset_index()
            
            high_risk = high_risk.sort_values('risk', ascending=False).head(10)
            high_risk['risk'] = high_risk['risk'].round(1)
            
            if not high_risk.empty:
                st.dataframe(high_risk, use_container_width=True, height=300)
            else:
                st.success("✅ No high-risk meters")
        else:
            st.info("No meter data available")
    
    with col2:
        st.markdown("### 🔌 SUSPICIOUS TRANSFORMERS")
        
        if not tlid_df.empty and 'is_suspicious' in tlid_df.columns:
            suspicious_tlids = tlid_df[tlid_df['is_suspicious'] == 1].groupby('tlid').agg({
                'loss_ratio': 'mean',
                'loss_kwh': 'mean',
                'meter_count': 'first'
            }).reset_index()
            
            suspicious_tlids = suspicious_tlids.sort_values('loss_ratio', ascending=False).head(10)
            if 'loss_ratio' in suspicious_tlids.columns:
                suspicious_tlids['loss_ratio'] = (suspicious_tlids['loss_ratio'] * 100).round(2)
            
            if not suspicious_tlids.empty:
                st.dataframe(suspicious_tlids, use_container_width=True, height=300)
            else:
                st.success("✅ No suspicious TLIDs")
        else:
            st.info("No TLID data available")
    
    # ===================== FILE STATUS =====================
    st.markdown("---")
    st.markdown("### 📁 Data File Status")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        last_mod = get_last_modified(ALERTS_FILE)
        status = "🟢" if last_mod and (datetime.now() - last_mod).seconds < 60 else "🟡"
        st.metric("Alerts File", f"{status} {last_mod.strftime('%H:%M:%S') if last_mod else 'N/A'}")
    
    with col2:
        last_mod = get_last_modified(METER_SCORES_FILE)
        status = "🟢" if last_mod and (datetime.now() - last_mod).seconds < 60 else "🟡"
        st.metric("Meter Scores", f"{status} {last_mod.strftime('%H:%M:%S') if last_mod else 'N/A'}")
    
    with col3:
        last_mod = get_last_modified(TLID_LOSS_FILE)
        status = "🟢" if last_mod and (datetime.now() - last_mod).seconds < 60 else "🟡"
        st.metric("TLID Loss", f"{status} {last_mod.strftime('%H:%M:%S') if last_mod else 'N/A'}")
    
    # Auto-refresh
    time.sleep(refresh_interval)
    st.rerun()

if __name__ == "__main__":
    main()