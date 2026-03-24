import cv2
import numpy as np
import base64
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import json
import asyncio
import mediapipe as mp
from typing import List, Dict, Any, Optional
import os
import time
import sqlite3
from datetime import datetime
import uuid
from io import BytesIO
from PIL import Image
import face_recognition
import pickle
import hashlib

# Initialize FastAPI app
app = FastAPI(title="Smart Access Control System")

# Initialize templates
templates = Jinja2Templates(directory="templates")

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# Database setup
def init_db():
    conn = sqlite3.connect('access_control.db')
    cursor = conn.cursor()
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        contact_number TEXT,
        unique_id TEXT UNIQUE NOT NULL,
        face_encoding BLOB,
        registration_date TEXT,
        last_access TEXT,
        access_count INTEGER DEFAULT 0
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS access_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        access_time TEXT,
        granted BOOLEAN,
        FOREIGN KEY (user_id) REFERENCES users (id)
    )
    ''')
    
    conn.commit()
    conn.close()

init_db()

# Global variables
current_user = None
face_encodings = {}
authorized_user = None
face_recognition_tolerance = 0.4
warning_active = False
warning_start_time = 0

registration_state = {
    'active': False,
    'captured_image': None,
    'face_location': None
}

def validate_and_convert_image(image):
    """
    Validate and convert image to proper format for face_recognition library.
    Returns a validated RGB numpy array or None if conversion fails.
    """
    try:
        # Check if image is None or empty
        if image is None:
            print("Error: Image is None")
            return None
            
        if not isinstance(image, np.ndarray):
            print(f"Error: Image is not a numpy array, type: {type(image)}")
            return None
        
        if image.size == 0:
            print("Error: Image has size 0")
            return None
        
        print(f"Input image shape: {image.shape}, dtype: {image.dtype}")
        
        # Make a writable copy
        img = np.array(image, dtype=np.uint8, copy=True)
        
        # Handle different image formats
        if len(img.shape) == 2:
            # Grayscale image - convert to RGB
            print("Converting grayscale to RGB")
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif len(img.shape) == 3:
            if img.shape[2] == 4:
                # BGRA - convert to RGB
                print("Converting BGRA to RGB")
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            elif img.shape[2] == 3:
                # BGR to RGB (OpenCV default)
                print("Converting BGR to RGB")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif img.shape[2] == 1:
                # Single channel with 3D shape
                print("Converting single channel to RGB")
                img = cv2.cvtColor(img.squeeze(), cv2.COLOR_GRAY2RGB)
            else:
                print(f"Error: Unexpected number of channels: {img.shape[2]}")
                return None
        else:
            print(f"Error: Unexpected image shape: {img.shape}")
            return None
        
        # Ensure dtype is uint8
        if img.dtype != np.uint8:
            print(f"Converting dtype from {img.dtype} to uint8")
            if np.issubdtype(img.dtype, np.floating):
                if img.max() <= 1.0:
                    img = (img * 255.0).astype(np.uint8)
                else:
                    img = np.clip(img, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        
        # Ensure contiguous memory layout
        if not img.flags['C_CONTIGUOUS']:
            print("Making array C-contiguous")
            img = np.ascontiguousarray(img)
        
        # Verify dimensions
        if img.shape[0] == 0 or img.shape[1] == 0:
            print("Error: Image has zero height or width")
            return None
        
        # Final validation
        if len(img.shape) != 3 or img.shape[2] != 3:
            print(f"Error: Final shape validation failed. Shape: {img.shape}")
            return None
            
        if img.dtype != np.uint8:
            print(f"Error: Final dtype validation failed. dtype: {img.dtype}")
            return None
        
        print(f"Successfully validated image. Final shape: {img.shape}, dtype: {img.dtype}")
        return img
        
    except Exception as e:
        print(f"Error in validate_and_convert_image: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def load_face_encodings():
    """Load face encodings from database into memory"""
    global face_encodings
    conn = sqlite3.connect('access_control.db')
    cursor = conn.cursor()
    
    cursor.execute("SELECT id, unique_id, face_encoding FROM users")
    users = cursor.fetchall()
    
    for user_id, unique_id, encoding_blob in users:
        if encoding_blob:
            try:
                encoding = pickle.loads(encoding_blob)
                face_encodings[unique_id] = {
                    'id': user_id,
                    'encoding': encoding
                }
            except Exception as e:
                print(f"Error loading face encoding for user {unique_id}: {str(e)}")
    
    conn.close()
    print(f"Loaded {len(face_encodings)} face encodings")

load_face_encodings()

def match_face(face_box, reference_box):
    """Calculate IoU between two face bounding boxes"""
    if reference_box is None:
        return True
    
    x1, y1, x2, y2 = face_box
    ref_x1, ref_y1, ref_x2, ref_y2 = reference_box
    
    x_left = max(x1, ref_x1)
    y_top = max(y1, ref_y1)
    x_right = min(x2, ref_x2)
    y_bottom = min(y2, ref_y2)
    
    if x_right < x_left or y_bottom < y_top:
        return False
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    face_area = (x2 - x1) * (y2 - y1)
    ref_area = (ref_x2 - ref_x1) * (ref_y2 - ref_y1)
    union_area = face_area + ref_area - intersection_area
    
    iou = intersection_area / union_area
    return iou > face_recognition_tolerance

def recognize_face(face_image):
    """Recognize a face from the database with robust error handling"""
    if not face_encodings:
        print("No face encodings loaded")
        return None
    
    try:
        # Validate and convert image
        rgb_image = validate_and_convert_image(face_image)
        if rgb_image is None:
            print("Image validation failed")
            return None
        
        # Get face locations
        face_locations = face_recognition.face_locations(rgb_image, model="hog")
        
        if not face_locations:
            print("No face locations found")
            return None
        
        # Get face encodings
        face_encodings_in_image = face_recognition.face_encodings(rgb_image, face_locations)
        
        if not face_encodings_in_image:
            print("No face encodings generated")
            return None
        
        # Compare with known faces
        for face_encoding in face_encodings_in_image:
            for unique_id, user_data in face_encodings.items():
                matches = face_recognition.compare_faces(
                    [user_data['encoding']], 
                    face_encoding, 
                    tolerance=0.6
                )
                
                if matches[0]:
                    print(f"Face matched: {unique_id}")
                    return unique_id
        
        print("No matching face found")
        return None
        
    except Exception as e:
        print(f"Error in recognize_face: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def process_frame(frame, detect_faces=True, register_mode=False):
    """Process video frame for face detection and recognition"""
    global authorized_user, warning_active, warning_start_time, registration_state, current_user
    
    results = {
        "faces": [],
        "warning": None,
        "registration": None,
        "access": None
    }
    
    if detect_faces:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = face_detection.process(rgb_frame)
        
        detected_faces = []
        
        if face_results.detections:
            for detection in face_results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                
                x1, y1, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
                x2, y2 = x1 + w, y1 + h
                
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                
                confidence = detection.score[0]
                
                if x2 > x1 and y2 > y1:
                    face_box = [x1, y1, x2, y2]
                    face_image = frame[y1:y2, x1:x2].copy()
                    
                    if face_image is not None and face_image.size > 0:
                        detected_faces.append({
                            "box": face_box,
                            "confidence": confidence,
                            "image": face_image
                        })
        
        # Registration mode
        if register_mode and detected_faces:
            if not registration_state['active']:
                registration_state['active'] = True
                registration_state['captured_image'] = detected_faces[0]['image']
                registration_state['face_location'] = detected_faces[0]['box']
                
                results["registration"] = {
                    "status": "captured",
                    "message": "Face captured. Please enter user details."
                }
        elif register_mode and registration_state['active']:
            results["registration"] = {
                "status": "waiting_for_details",
                "message": "Face captured. Please enter user details."
            }
        elif not register_mode:
            # Normal access control mode
            if len(detected_faces) > 1:
                if not warning_active:
                    warning_active = True
                    warning_start_time = time.time()
                
                results["warning"] = {
                    "message": "Multiple faces detected. Only authorized user will be processed.",
                    "timestamp": warning_start_time
                }
                
                if authorized_user is not None:
                    for face in detected_faces:
                        if match_face(face["box"], authorized_user):
                            results["faces"].append({
                                "box": face["box"],
                                "confidence": face["confidence"]
                            })
                            break
                else:
                    authorized_user = detected_faces[0]["box"]
                    results["faces"].append({
                        "box": detected_faces[0]["box"],
                        "confidence": detected_faces[0]["confidence"]
                    })
            elif len(detected_faces) == 1:
                warning_active = False
                results["warning"] = None
                
                recognized_id = recognize_face(detected_faces[0]["image"])
                
                if recognized_id:
                    results["faces"].append({
                        "box": detected_faces[0]["box"],
                        "confidence": detected_faces[0]["confidence"]
                    })
                    results["access"] = {
                        "status": "recognized",
                        "user_id": recognized_id,
                        "message": f"User {recognized_id} recognized. Please verify your ID."
                    }
                    current_user = recognized_id
                else:
                    results["faces"].append({
                        "box": detected_faces[0]["box"],
                        "confidence": detected_faces[0]["confidence"]
                    })
                    results["access"] = {
                        "status": "unrecognized",
                        "message": "Face not recognized. Please register or try again."
                    }
                    current_user = None
                
                if authorized_user is None or match_face(detected_faces[0]["box"], authorized_user):
                    authorized_user = detected_faces[0]["box"]
            else:
                warning_active = False
                results["warning"] = None
                results["access"] = None
                current_user = None
    
    return frame, results

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)
    
    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)

manager = ConnectionManager()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        detect_faces = True
        register_mode = False
        
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                settings = json.loads(data)
                detect_faces = settings.get("detect_faces", True)
                register_mode = settings.get("register_mode", False)
            except asyncio.TimeoutError:
                pass
            
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame, results = process_frame(frame, detect_faces, register_mode)
            
            for face in results["faces"]:
                x1, y1, x2, y2 = face["box"]
                cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if results.get("access") and results["access"]["status"] == "recognized":
                    cv2.putText(processed_frame, f"Recognized: {results['access']['user_id']}", 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                elif results.get("access") and results["access"]["status"] == "unrecognized":
                    cv2.putText(processed_frame, "Unrecognized", 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                else:
                    cv2.putText(processed_frame, f"Face: {face['confidence']:.2f}", 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            if results["warning"]:
                cv2.putText(processed_frame, results["warning"]["message"], 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            if results["registration"]:
                cv2.putText(processed_frame, results["registration"]["message"], 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            if results["access"]:
                cv2.putText(processed_frame, results["access"]["message"], 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            _, buffer = cv2.imencode('.jpg', processed_frame)
            frame_bytes = buffer.tobytes()
            frame_b64 = base64.b64encode(frame_bytes).decode('utf-8')
            
            await manager.send_personal_message(
                json.dumps({
                    "frame": frame_b64,
                    "results": results
                }),
                websocket
            )
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        cap.release()
    except Exception as e:
        print(f"WebSocket Error: {e}")
        import traceback
        traceback.print_exc()
        cap.release()
        manager.disconnect(websocket)

@app.post("/register_user")
async def register_user(request: Request):
    """Register a new user with captured face image and details"""
    global registration_state
    
    try:
        if not registration_state['active'] or registration_state['captured_image'] is None:
            raise HTTPException(status_code=400, detail="No face captured for registration")
        
        form_data = await request.form()
        name = form_data.get("name")
        contact_number = form_data.get("contact_number")
        unique_id = form_data.get("unique_id")
        
        if not name or not unique_id:
            raise HTTPException(status_code=400, detail="Name and unique ID are required")
        
        conn = sqlite3.connect('access_control.db')
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE unique_id = ?", (unique_id,))
        existing_user = cursor.fetchone()
        
        if existing_user:
            conn.close()
            raise HTTPException(status_code=400, detail="Unique ID already exists")
        
        # Validate and convert the captured image
        face_image = registration_state['captured_image']
        rgb_image = validate_and_convert_image(face_image)
        
        if rgb_image is None:
            conn.close()
            raise HTTPException(status_code=400, detail="Failed to process face image")
        
        # Save debug image
        debug_path = f"debug_registration_{unique_id}.jpg"
        cv2.imwrite(debug_path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
        print(f"Saved debug image: {debug_path}")
        
        # Detect faces
        face_locations = face_recognition.face_locations(rgb_image, model="hog")
        
        if not face_locations:
            conn.close()
            raise HTTPException(status_code=400, detail="No face detected in the captured image")
        
        print(f"Found {len(face_locations)} face(s)")
        
        # Generate face encodings
        face_encodings_in_image = face_recognition.face_encodings(rgb_image, face_locations)
        
        if not face_encodings_in_image:
            conn.close()
            raise HTTPException(status_code=400, detail="Could not generate face encoding")
        
        face_encoding = face_encodings_in_image[0]
        encoding_blob = pickle.dumps(face_encoding)
        print(f"Generated face encoding: {len(encoding_blob)} bytes")
        
        # Save to database
        registration_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO users (name, contact_number, unique_id, face_encoding, registration_date) VALUES (?, ?, ?, ?, ?)",
            (name, contact_number, unique_id, encoding_blob, registration_date)
        )
        
        user_id = cursor.lastrowid
        conn.commit()
        
        # Verify saved data
        cursor.execute("SELECT face_encoding FROM users WHERE id = ?", (user_id,))
        saved_encoding_blob = cursor.fetchone()[0]
        print(f"Verified saved encoding: {len(saved_encoding_blob)} bytes")
        
        conn.close()
        
        # Update in-memory encodings
        face_encodings[unique_id] = {
            'id': user_id,
            'encoding': face_encoding
        }
        
        # Reset registration state
        registration_state = {
            'active': False,
            'captured_image': None,
            'face_location': None
        }
        
        return {"message": "User registered successfully", "user_id": user_id}
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Registration error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/verify_access")
async def verify_access(request: Request):
    """Verify user identity and grant access"""
    global current_user
    
    try:
        form_data = await request.form()
        unique_id = form_data.get("unique_id")
        
        if not unique_id:
            raise HTTPException(status_code=400, detail="Unique ID is required")
        
        if not current_user:
            raise HTTPException(status_code=400, detail="No face currently recognized")
        
        if current_user != unique_id:
            raise HTTPException(status_code=401, detail="ID does not match recognized face")
        
        conn = sqlite3.connect('access_control.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM users WHERE unique_id = ?", (unique_id,))
        user_data = cursor.fetchone()
        
        if user_data:
            user_id = user_data[0]
            access_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            cursor.execute(
                "INSERT INTO access_logs (user_id, access_time, granted) VALUES (?, ?, ?)",
                (user_id, access_time, True)
            )
            
            cursor.execute(
                "UPDATE users SET last_access = ?, access_count = access_count + 1 WHERE id = ?",
                (access_time, user_id)
            )
            
            conn.commit()
        
        conn.close()
        
        return {"message": "Access verified successfully", "user_id": unique_id}
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Verification error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/users")
async def get_users():
    """Get all registered users"""
    conn = sqlite3.connect('access_control.db')
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT id, name, contact_number, unique_id, registration_date, last_access, access_count FROM users ORDER BY registration_date DESC"
    )
    users = cursor.fetchall()
    
    conn.close()
    
    return [
        {
            "id": user[0],
            "name": user[1],
            "contact_number": user[2],
            "unique_id": user[3],
            "registration_date": user[4],
            "last_access": user[5],
            "access_count": user[6]
        }
        for user in users
    ]

@app.delete("/users/{user_id}")
async def delete_user(user_id: int):
    """Delete a user from the database"""
    try:
        conn = sqlite3.connect('access_control.db')
        cursor = conn.cursor()
        
        # Get unique_id before deleting
        cursor.execute("SELECT unique_id FROM users WHERE id = ?", (user_id,))
        result = cursor.fetchone()
        
        if not result:
            conn.close()
            raise HTTPException(status_code=404, detail="User not found")
        
        unique_id = result[0]
        
        # Delete access logs first (foreign key constraint)
        cursor.execute("DELETE FROM access_logs WHERE user_id = ?", (user_id,))
        
        # Delete user
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        
        conn.commit()
        conn.close()
        
        # Remove from in-memory cache
        if unique_id in face_encodings:
            del face_encodings[unique_id]
        
        return {"message": "User deleted successfully", "user_id": user_id}
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Delete error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.put("/users/{user_id}")
async def update_user(user_id: int, request: Request):
    """Update user information"""
    try:
        form_data = await request.form()
        name = form_data.get("name")
        contact_number = form_data.get("contact_number")
        
        if not name:
            raise HTTPException(status_code=400, detail="Name is required")
        
        conn = sqlite3.connect('access_control.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM users WHERE id = ?", (user_id,))
        if not cursor.fetchone():
            conn.close()
            raise HTTPException(status_code=404, detail="User not found")
        
        cursor.execute(
            "UPDATE users SET name = ?, contact_number = ? WHERE id = ?",
            (name, contact_number, user_id)
        )
        
        conn.commit()
        conn.close()
        
        return {"message": "User updated successfully", "user_id": user_id}
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"Update error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/access_logs")
async def get_access_logs():
    """Get access logs"""
    conn = sqlite3.connect('access_control.db')
    cursor = conn.cursor()
    
    cursor.execute(
        """
        SELECT al.id, u.name, u.unique_id, al.access_time, al.granted 
        FROM access_logs al
        JOIN users u ON al.user_id = u.id
        ORDER BY al.access_time DESC
        LIMIT 100
        """
    )
    logs = cursor.fetchall()
    
    conn.close()
    
    return [
        {
            "id": log[0],
            "name": log[1],
            "unique_id": log[2],
            "access_time": log[3],
            "granted": log[4]
        }
        for log in logs
    ]

@app.get("/dashboard")
async def dashboard(request: Request):
    """Dashboard page for managing users and viewing access logs"""
    return templates.TemplateResponse("dashboard.html", {"request": request})

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r") as f:
        return HTMLResponse(content=f.read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)