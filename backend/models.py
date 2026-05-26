from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    image_path = db.Column(db.String(512), nullable=False)
    heatmap_path = db.Column(db.String(512), nullable=True)
    is_fractured = db.Column(db.Boolean, nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    body_part = db.Column(db.String(50), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "filename": self.filename,
            "is_fractured": self.is_fractured,
            "confidence": f"{self.confidence:.2%}",
            "body_part": self.body_part,
            "heatmap_url": f"/api/uploads/{self.heatmap_path}" if self.heatmap_path else None,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S")
        }
