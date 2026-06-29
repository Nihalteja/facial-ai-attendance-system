import os
import json
import cv2
import datetime
import numpy as np
from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from backend.database import engine, get_db, Base
from backend import models, schemas, face_service

# Initialize database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(title="AI Facial Recognition Attendance API")

# Add CORS middleware to allow Streamlit or local web apps to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/register", response_model=schemas.UserResponse)
async def register_user(
    name: str = Form(...),
    employee_id: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # Check if employee_id already exists
    db_user = db.query(models.User).filter(models.User.employee_id == employee_id).first()
    if db_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Employee ID already registered."
        )

    # Read and decode the image
    file_bytes = await file.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file."
        )

    # Get face embedding
    embedding = face_service.get_embedding(image)
    if embedding is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face detected or embedding extraction failed. Please try again with a clearer image."
        )

    # Save user to DB
    new_user = models.User(
        name=name,
        employee_id=employee_id,
        embedding=json.dumps(embedding)
    )
    db.add(new_user)
    try:
        db.commit()
        db.refresh(new_user)
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error: {e}"
        )

    return new_user

@app.post("/verify")
async def verify_user(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # Read and decode image
    file_bytes = await file.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file."
        )

    # Get face embedding
    query_embedding = face_service.get_embedding(image)
    if query_embedding is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No face detected or embedding extraction failed."
        )

    # Fetch all registered users
    users = db.query(models.User).all()
    if not users:
        return {
            "status": "no_users",
            "message": "No registered users in the database.",
            "distance": 2.0
        }

    # Find the best match (ArcFace cosine distance threshold ~0.68)
    best_match, distance = face_service.find_best_match(query_embedding, users)

    if best_match is None:
        return {
            "status": "unknown",
            "message": "Face not recognized.",
            "distance": distance
        }

    # Check for duplicate check-ins within the last 5 minutes to prevent spam
    five_minutes_ago = datetime.datetime.utcnow() - datetime.timedelta(minutes=5)
    recent_log = db.query(models.AttendanceLog).filter(
        models.AttendanceLog.user_id == best_match.id,
        models.AttendanceLog.timestamp >= five_minutes_ago
    ).first()

    if recent_log:
        return {
            "status": "already_logged",
            "message": f"Attendance already logged recently for {best_match.name}.",
            "user": {
                "id": best_match.id,
                "name": best_match.name,
                "employee_id": best_match.employee_id
            },
            "distance": distance,
            "timestamp": recent_log.timestamp.isoformat()
        }

    # Log attendance
    log_entry = models.AttendanceLog(
        user_id=best_match.id,
        status="Present"
    )
    db.add(log_entry)
    try:
        db.commit()
        db.refresh(log_entry)
    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error while logging attendance: {e}"
        )

    return {
        "status": "success",
        "message": f"Attendance logged for {best_match.name}!",
        "user": {
            "id": best_match.id,
            "name": best_match.name,
            "employee_id": best_match.employee_id
        },
        "distance": distance,
        "timestamp": log_entry.timestamp.isoformat()
    }

@app.get("/users", response_model=list[schemas.UserResponse])
def get_users(db: Session = Depends(get_db)):
    return db.query(models.User).order_by(models.User.registered_at.desc()).all()

@app.delete("/users/{employee_id}")
def delete_user(employee_id: str, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.employee_id == employee_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found."
        )
    db.delete(user)
    db.commit()
    return {"message": f"User {employee_id} deleted successfully."}

@app.get("/logs", response_model=list[schemas.AttendanceLogResponse])
def get_logs(db: Session = Depends(get_db)):
    return db.query(models.AttendanceLog).order_by(models.AttendanceLog.timestamp.desc()).all()
