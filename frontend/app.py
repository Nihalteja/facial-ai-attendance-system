import streamlit as st
import cv2
import requests
import numpy as np
import pandas as pd
import time
import os
import datetime

# FastAPI base URL
API_URL = "http://127.0.0.1:8000"

# Create a requests session that ignores system environment proxies
http = requests.Session()
http.trust_env = False

st.set_page_config(
    page_title="AI Facial Recognition Attendance",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design aesthetics
st.markdown("""
<style>
    /* Styling for titles and cards */
    .main-header {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        color: #718096;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f7fafc;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border-left: 5px solid #667eea;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-title {
        font-size: 0.9rem;
        color: #4a5568;
        text-transform: uppercase;
        font-weight: bold;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2d3748;
        margin-top: 5px;
    }
    /* Dark mode adjustments if user has dark theme */
    @media (prefers-color-scheme: dark) {
        .metric-card {
            background-color: #1a202c;
            border-left: 5px solid #a3bffa;
        }
        .metric-title {
            color: #a0aec0;
        }
        .metric-value {
            color: #f7fafc;
        }
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if backend is online
def check_backend_status():
    try:
        # Simple health check endpoint or just checking connection
        http.get(f"{API_URL}/users", timeout=2)
        return True
    except requests.RequestException:
        return False

# Initialize session state variables
if "attendance_success" not in st.session_state:
    st.session_state.attendance_success = None
if "last_verified_name" not in st.session_state:
    st.session_state.last_verified_name = None
if "last_verified_time" not in st.session_state:
    st.session_state.last_verified_time = 0

# App Header
st.markdown("<div class='main-header'>AI Attendance System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Facial Recognition Attendance Registry and Log Dashboard</div>", unsafe_allow_html=True)

# Backend Status check in Sidebar
is_online = check_backend_status()
with st.sidebar:
    st.markdown("### System Status")
    if is_online:
        st.success("🟢 FastAPI Backend: Connected")
    else:
        st.error("🔴 FastAPI Backend: Offline")
        st.warning("Please ensure the FastAPI backend is running at http://127.0.0.1:8000")
        
    st.markdown("---")
    st.markdown("### Navigation")
    menu = st.radio(
        "Go to page:",
        ["📊 Dashboard", "📷 Mark Attendance (Webcam)", "👤 Register New User"]
    )




# Page 1: Dashboard
if menu == "📊 Dashboard":
    st.markdown("### 📊 Metrics & Attendance Log")
    
    if not is_online:
        st.info("Please start the backend server to load dashboard data.")
    else:
        # Fetch metrics
        users_resp = http.get(f"{API_URL}/users")
        logs_resp = http.get(f"{API_URL}/logs")
        
        users_data = users_resp.json() if users_resp.status_code == 200 else []
        logs_data = logs_resp.json() if logs_resp.status_code == 200 else []
        
        # Calculate statistics
        total_registered = len(users_data)
        
        # Find unique users who checked in today
        today = datetime.date.today().isoformat()
        checked_in_today_set = set()
        for log in logs_data:
            # Parse datetime string from UTC
            log_time = datetime.datetime.fromisoformat(log["timestamp"].replace("Z", "+00:00"))
            log_date_local = log_time.astimezone().date().isoformat()
            if log_date_local == today:
                checked_in_today_set.add(log["user_id"])
        
        present_today = len(checked_in_today_set)
        absent_today = max(0, total_registered - present_today)
        
        # Display Metric Cards
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Registered Users</div>
                <div class="metric-value">{total_registered}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #48bb78;">
                <div class="metric-title">Present Today</div>
                <div class="metric-value">{present_today}</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #f56565;">
                <div class="metric-title">Absent Today</div>
                <div class="metric-value">{absent_today}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Attendance Logs Table
        st.markdown("#### Recent Activity Logs")
        if not logs_data:
            st.info("No attendance records found.")
        else:
            # Convert logs data to pandas DataFrame for display
            formatted_logs = []
            for log in logs_data:
                # Convert UTC timestamp from API to local time for display
                dt = datetime.datetime.fromisoformat(log["timestamp"].replace("Z", "+00:00"))
                local_dt = dt.astimezone()
                formatted_logs.append({
                    "Timestamp": local_dt.strftime("%Y-%m-%d %I:%M:%S %p"),
                    "Employee ID": log["user"]["employee_id"],
                    "Name": log["user"]["name"],
                    "Status": log["status"]
                })
            
            df_logs = pd.DataFrame(formatted_logs)
            st.dataframe(df_logs, use_container_width=True)
            
            # Export to CSV option
            csv = df_logs.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Logs to CSV",
                data=csv,
                file_name=f"attendance_logs_{today}.csv",
                mime="text/csv"
            )
            
        st.markdown("---")
        
        # User Directory Management
        st.markdown("#### Registered Users Directory")
        if not users_data:
            st.info("No users registered yet. Use the 'Register New User' page to add one.")
        else:
            users_list = []
            for u in users_data:
                reg_dt = datetime.datetime.fromisoformat(u["registered_at"].replace("Z", "+00:00")).astimezone()
                users_list.append({
                    "Employee ID": u["employee_id"],
                    "Name": u["name"],
                    "Registered At": reg_dt.strftime("%Y-%m-%d %I:%M %p")
                })
            df_users = pd.DataFrame(users_list)
            st.dataframe(df_users, use_container_width=True)
            
            # Delete User Section
            st.markdown("##### Remove User Profile")
            delete_col1, delete_col2 = st.columns([3, 1])
            with delete_col1:
                selected_user_id = st.selectbox(
                    "Select Employee ID to remove:",
                    options=[u["employee_id"] for u in users_data],
                    key="delete_user_select"
                )
            with delete_col2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("❌ Delete Profile", use_container_width=True):
                    confirm = st.warning(f"Are you sure you want to delete user {selected_user_id}?")
                    # Standard button triggers deletion directly
                    resp = http.delete(f"{API_URL}/users/{selected_user_id}")
                    if resp.status_code == 200:
                        st.success(f"Successfully deleted user {selected_user_id}")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(f"Failed to delete: {resp.text}")

# Page 2: Mark Attendance
elif menu == "📷 Mark Attendance (Webcam)":
    st.markdown("### 📷 Face Recognition Attendance Check-In")
    
    if not is_online:
        st.error("FastAPI Backend is Offline. Please start the server at http://127.0.0.1:8000 first.")
    else:
        st.info("Allow camera permissions, look at the camera, and click 'Take Photo' to verify attendance.")
        
        # Native browser-based camera input (secure, robust, device-agnostic)
        captured_photo = st.camera_input("Smile for the camera!")
        
        if captured_photo is not None:
            files = {"file": ("face.jpg", captured_photo.getvalue(), "image/jpeg")}
            with st.spinner("Verifying identity..."):
                try:
                    resp = http.post(f"{API_URL}/verify", files=files)
                    if resp.status_code == 200:
                        data = resp.json()
                        status_code = data.get("status")
                        
                        if status_code == "success":
                            st.success(f"✅ **Attendance Logged!** Welcome **{data['user']['name']}** (Employee ID: {data['user']['employee_id']})")
                            st.balloons()
                        elif status_code == "already_logged":
                            st.info(f"ℹ️ {data['message']}")
                        elif status_code == "unknown":
                            st.error(f"❌ **Failed:** {data['message']} (Similarity Distance: {data['distance']:.3f})")
                        elif status_code == "no_users":
                            st.warning("⚠️ **Database Empty:** Please register a face profile first!")
                    else:
                        st.error(f"Error {resp.status_code}: {resp.text}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")
        
        # Manual image upload fallback
        st.markdown("---")
        st.markdown("#### Fallback: Upload Photo Verification")
        uploaded_file = st.file_uploader("Upload a face image to mark attendance:", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            if st.button("Verify Uploaded Image"):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                with st.spinner("Analyzing face..."):
                    try:
                        resp = http.post(f"{API_URL}/verify", files=files)
                        if resp.status_code == 200:
                            data = resp.json()
                            if data["status"] in ["success", "already_logged"]:
                                st.success(f"✅ {data['message']} (Employee ID: {data['user']['employee_id']}, Cosine Distance: {data['distance']:.3f})")
                            else:
                                st.error(f"❌ Verification failed: {data['message']} (Distance: {data['distance']:.3f})")
                        else:
                            st.error(f"Error {resp.status_code}: {resp.text}")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")

# Page 3: Register New User
elif menu == "👤 Register New User":
    st.markdown("### 👤 Register Face Profile")
    
    if not is_online:
        st.error("FastAPI Backend is Offline. Please start the server at http://127.0.0.1:8000 first.")
    else:
        col_reg1, col_reg2 = st.columns([1, 1])
        
        with col_reg1:
            st.markdown("#### User Information")
            reg_name = st.text_input("Full Name:", placeholder="e.g. John Doe")
            reg_id = st.text_input("Employee ID / Roll Number:", placeholder="e.g. EMP-101")
            
            st.markdown("##### Face Capture Mode")
            capture_mode = st.radio("Capture Source:", ["📸 Streamlit Camera (Easiest)", "📁 Upload Profile Picture"])
            
            # File Upload Source
            uploaded_photo = None
            if capture_mode == "📁 Upload Profile Picture":
                uploaded_photo = st.file_uploader("Choose face image:", type=["jpg", "jpeg", "png"])
            
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.button("Register Face Profile", type="primary", use_container_width=True)
        
        with col_reg2:
            st.markdown("#### Face Capture")
            
            captured_photo = None
            if capture_mode == "📸 Streamlit Camera (Easiest)":
                captured_photo = st.camera_input("Smile for the camera!")
            elif uploaded_photo is not None:
                st.image(uploaded_photo, caption="Uploaded Photo Preview", use_container_width=True)
        
        # Form submission logic
        if submitted:
            if not reg_name or not reg_id:
                st.error("Please fill in both Name and Employee ID fields.")
            else:
                photo_source = captured_photo if capture_mode == "📸 Streamlit Camera (Easiest)" else uploaded_photo
                
                if photo_source is None:
                    st.error("Please capture a photo or upload an image to register.")
                else:
                    files = {"file": ("register.jpg", photo_source.getvalue(), "image/jpeg")}
                    data = {"name": reg_name, "employee_id": reg_id}
                    
                    with st.spinner("Processing face embedding and saving profile..."):
                        try:
                            resp = http.post(f"{API_URL}/register", data=data, files=files)
                            if resp.status_code == 200:
                                res_json = resp.json()
                                st.success(f"🎉 **Registration Successful!** user **{res_json['name']}** (ID: {res_json['employee_id']}) has been registered.")
                                st.balloons()
                            else:
                                err_detail = resp.json().get("detail", "Unknown error occurred.")
                                st.error(f"❌ **Registration Failed:** {err_detail}")
                        except Exception as e:
                            st.error(f"Connection failed: {e}")
