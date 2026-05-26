import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from models import db, Prediction
from model_utils import InferenceEngine
import uuid

app = Flask(__name__)
CORS(app)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'database.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

db.init_app(app)

# Initialize Inference Engine
# Loading best_model.pth from the local backend directory
MODEL_PATH = os.path.join(BASE_DIR, 'best_model.pth')
engine = None

try:
    engine = InferenceEngine(MODEL_PATH)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")

with app.app_context():
    db.create_all()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file and allowed_file(file.filename):
        # Secure filename and add unique ID
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = secure_filename(f"{uuid.uuid4()}.{ext}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Perform prediction with heatmap generation
            result = engine.predict(filepath, output_dir=app.config['UPLOAD_FOLDER'])
            
            # Save to database
            new_prediction = Prediction(
                filename=file.filename,
                image_path=filename,
                heatmap_path=result['heatmap_url'],
                is_fractured=result['is_fractured'],
                confidence=result['confidence'],
                body_part=result['body_part']
            )
            db.session.add(new_prediction)
            db.session.commit()
            
            return jsonify({
                "success": True,
                "prediction": new_prediction.to_dict(),
                "image_url": f"/api/uploads/{filename}"
            })
            
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    return jsonify({"error": "Invalid file type"}), 400

@app.route('/api/history', methods=['GET'])
def get_history():
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).all()
    return jsonify([p.to_dict() for p in predictions])

@app.route('/api/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
