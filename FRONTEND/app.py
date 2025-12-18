from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import mysql.connector
import os
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Database configuration
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'rishabh',
    'database': 'badminton_stroke_db'
}

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Stroke classes (must match your training)
STROKE_CLASSES = ['backhand_drive', 'backhand_net_shot', 'forehand_clear', 
                  'forehand_drive', 'forehand_lift', 'forehand_net_shot']

# -----------------------------
# CNN Feature Extractor (Same as training)
# -----------------------------
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(base.children())[:-1])
        self.output_dim = base.fc.in_features

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feat = self.features(x)
        feat = feat.view(B, T, -1)
        return feat

# -----------------------------
# GRU Model (Same as training)
# -----------------------------
class GRUModel(nn.Module):
    def __init__(self, cnn_feat_dim=512, hidden_dim=256, num_classes=6, num_layers=1):
        super().__init__()
        self.cnn = CNNFeatureExtractor()
        self.gru = nn.GRU(cnn_feat_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, video):
        feat = self.cnn(video)
        _, h_n = self.gru(feat)
        out = self.fc(h_n[-1])
        return out

# Load the trained model
def load_model(model_path='best_gru_model.pth'):
    model = GRUModel(
        cnn_feat_dim=512,
        hidden_dim=256,
        num_classes=len(STROKE_CLASSES),
        num_layers=1
    )
    
    # Load the saved state dict
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model

# Try to load the model
try:
    model = load_model('best_gru_model.pth')
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Transform for video frames (same as training)
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_db_connection():
    return mysql.connector.connect(**db_config)

def extract_frames(video_path, num_frames=16):
    """
    Extract frames from video and preprocess them for the model
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    # Get total frames and calculate frame indices to sample
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise ValueError("Video has no frames or cannot be read")
    
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
            
        if i in frame_indices:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            # Apply transformations
            transformed_frame = transform(pil_image)
            frames.append(transformed_frame)
    
    cap.release()
    
    # If we couldn't get enough frames, duplicate the last frame
    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else torch.zeros(3, 112, 112))
    
    # Stack frames and add batch dimension
    video_tensor = torch.stack(frames).unsqueeze(0)  # Shape: (1, num_frames, 3, 112, 112)
    return video_tensor

def predict_stroke(video_path):
    """
    Predict the stroke type from video using the trained GRU model
    """
    if model is None:
        raise Exception("Model not loaded properly")
    
    # Extract and preprocess frames
    video_tensor = extract_frames(video_path)
    video_tensor = video_tensor.to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(video_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = STROKE_CLASSES[predicted.item()]
        confidence_score = confidence.item()
    
    return predicted_class, confidence_score

# Home route
@app.route('/')
def home():
    return render_template('home.html')

# About route
@app.route('/about')
def about():
    return render_template('about.html')

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute('SELECT * FROM users WHERE username = %s', (username,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('prediction'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

# Register route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('register.html')
        
        hashed_password = generate_password_hash(password)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                'INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)',
                (username, email, hashed_password)
            )
            conn.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except mysql.connector.IntegrityError:
            flash('Username or email already exists', 'error')
        finally:
            cursor.close()
            conn.close()
    
    return render_template('register.html')

# Logout route
@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out', 'info')
    return redirect(url_for('home'))

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if 'user_id' not in session:
        flash('Please log in to access this page', 'error')
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        print("POST request received")  # Debug
        print("Files in request:", request.files)  # Debug
        print("Form data:", request.form)  # Debug
        
        # Check if a file was uploaded
        if 'video' not in request.files:
            print("No 'video' in request.files")  # Debug
            flash('No file selected', 'error')
            return redirect(request.url)
        
        file = request.files['video']
        print(f"File object: {file}")  # Debug
        print(f"File filename: '{file.filename}'")  # Debug
        print(f"File content type: {file.content_type}")  # Debug
        
        if file.filename == '':
            print("File filename is empty")  # Debug
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            print(f"Original filename: {file.filename}")  # Debug
            print(f"Secure filename: {filename}")  # Debug
            
            # Add timestamp to filename to avoid conflicts
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            print(f"Saving to: {filepath}")  # Debug
            file.save(filepath)
            print("File saved successfully")  # Debug
            
            # Check if file actually exists
            if os.path.exists(filepath):
                print(f"File exists, size: {os.path.getsize(filepath)} bytes")  # Debug
            else:
                print("File was not saved properly")  # Debug
                flash('Error saving file', 'error')
                return redirect(request.url)
            
            try:
                # Process the video and make prediction using the GRU model
                if model is None:
                    flash('Prediction model is not available. Please try again later.', 'error')
                    return redirect(request.url)
                
                print("Starting prediction...")  # Debug
                predicted_class, confidence = predict_stroke(filepath)
                print(f"Prediction result: {predicted_class}, confidence: {confidence}")  # Debug
                
                # Save prediction to database
                conn = get_db_connection()
                cursor = conn.cursor()
                cursor.execute(
                    'INSERT INTO prediction_history (user_id, video_filename, prediction_result, confidence) VALUES (%s, %s, %s, %s)',
                    (session['user_id'], filename, predicted_class, confidence)
                )
                conn.commit()
                cursor.close()
                conn.close()
                
                # Store result in session for display
                session['last_prediction'] = {
                    'prediction': predicted_class,
                    'confidence': confidence,
                    'filename': filename
                }
                
                flash(f'Prediction complete! Result: {predicted_class}', 'success')
                return redirect(url_for('prediction_result'))
                
            except Exception as e:
                print(f"Error during prediction: {str(e)}")  # Debug
                import traceback
                traceback.print_exc()  # Debug
                flash(f'Error during prediction: {str(e)}', 'error')
                # Clean up the uploaded file if prediction fails
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(request.url)
        else:
            print(f"File not allowed: {file.filename}")  # Debug
            flash('File type not allowed. Please upload MP4, AVI, MOV, or MKV files.', 'error')
            return redirect(request.url)
    
    return render_template('prediction.html')

# Prediction Result route
@app.route('/prediction-result')
def prediction_result():
    if 'user_id' not in session:
        flash('Please log in to access this page', 'error')
        return redirect(url_for('login'))
    
    if 'last_prediction' not in session:
        flash('No prediction results found. Please analyze a video first.', 'error')
        return redirect(url_for('prediction'))
    
    result = session['last_prediction']
    return render_template('prediction_result.html', result=result)

# Dashboard route (protected)
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please log in to access this page', 'error')
        return redirect(url_for('login'))
    
    # Get page number from query parameters, default to 1
    page = request.args.get('page', 1, type=int)
    per_page = 10  # Number of items per page
    offset = (page - 1) * per_page
    
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    # Get total count for pagination
    cursor.execute(
        'SELECT COUNT(*) as total FROM prediction_history WHERE user_id = %s',
        (session['user_id'],)
    )
    total_count = cursor.fetchone()['total']
    total_pages = (total_count + per_page - 1) // per_page
    
    # Get paginated history
    cursor.execute(
        '''SELECT * FROM prediction_history 
           WHERE user_id = %s 
           ORDER BY prediction_time DESC 
           LIMIT %s OFFSET %s''',
        (session['user_id'], per_page, offset)
    )
    history = cursor.fetchall()
    
    cursor.close()
    conn.close()
    
    return render_template('dashboard.html', 
                         history=history, 
                         page=page, 
                         total_pages=total_pages,
                         total_count=total_count)

# API endpoint to delete a prediction record
@app.route('/api/delete-prediction/<int:prediction_id>', methods=['DELETE'])
def delete_prediction(prediction_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Verify the prediction belongs to the current user
    cursor.execute(
        'SELECT user_id FROM prediction_history WHERE id = %s',
        (prediction_id,)
    )
    prediction = cursor.fetchone()
    
    if not prediction:
        cursor.close()
        conn.close()
        return jsonify({'error': 'Prediction not found'}), 404
    
    if prediction[0] != session['user_id']:
        cursor.close()
        conn.close()
        return jsonify({'error': 'Unauthorized'}), 403
    
    # Delete the prediction
    cursor.execute(
        'DELETE FROM prediction_history WHERE id = %s',
        (prediction_id,)
    )
    conn.commit()
    cursor.close()
    conn.close()
    
    return jsonify({'success': True})

# API endpoint to get prediction history (for AJAX)
@app.route('/api/prediction-history')
def api_prediction_history():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        'SELECT * FROM prediction_history WHERE user_id = %s ORDER BY prediction_time DESC LIMIT 10',
        (session['user_id'],)
    )
    history = cursor.fetchall()
    cursor.close()
    conn.close()
    
    # Convert datetime objects to strings for JSON serialization
    for item in history:
        item['prediction_time'] = item['prediction_time'].strftime('%Y-%m-%d %H:%M:%S')
    
    return jsonify(history)

if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    # Check if model file exists
    if not os.path.exists('best_gru_model.pth'):
        print("⚠️ Warning: best_gru_model.pth not found. Please place your trained model file in the root directory.")
    
    app.run(debug=True)