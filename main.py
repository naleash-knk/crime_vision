from fastapi import FastAPI
from fastapi.responses import JSONResponse
import subprocess

app = FastAPI()

@app.get("/")
def root():
    return {"message": "CrimeVision API running"}

@app.get("/start_camera")
def start_camera():
    subprocess.Popen(["python", "scripts/realtime_detection.py"])
    return JSONResponse({"status": "Camera started"})
