import platform
from pathlib import Path
import streamlit as st

st.set_page_config(
    page_title="HbA1c Runtime Verification",
    layout="wide"
)

st.title("HbA1c Research Web Application")
st.info("Deployment environment test only. No clinical models or participant data.")

st.json({
    "python": platform.python_version(),
    "system": platform.system(),
    "architecture": platform.machine(),
    "libc": platform.libc_ver(),
    "streamlit": st.__version__
})

for filename in [
    "/sys/fs/cgroup/memory.max",
    "/sys/fs/cgroup/memory/memory.limit_in_bytes"
]:
    path = Path(filename)
    if path.exists():
        st.write("Memory limit:", path.read_text().strip())
        break

if st.button("Test Python Backend"):
    st.success("PASS: Python backend is running.")
