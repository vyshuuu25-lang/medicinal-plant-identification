from flask import Flask, request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("plant_model.keras")
labels = open("labels.txt").read().splitlines()

info = {
 "Tulsi": "Used for cold, cough and fever. It boosts immunity.",
 "AloeVera": "Used for skin burns, hair care and stomach acidity.",
 "Neem": "Used for skin allergy, itching and blood purification.",
 "Amla": "Rich in Vitamin C. Good for hair and eyes.",
 "Mint": "Used for stomach pain and indigestion.",
 "Ashwagandha": "Used to reduce stress and increase strength and energy.",
 "Turmeric": "Used for wounds, swelling and as an antiseptic.",
 "Ginger": "Used for cold, cough and digestion.",
 "Brahmi": "Used to improve memory and concentration.",
 "CurryLeaves": "Good for hair, eyes and digestion.",
 "Lemongrass": "Used for fever, cold and stomach problems.",
 "Giloy": "Used to boost immunity and reduce fever.",
}
default = "This is a medicinal plant used in Ayurvedic medicine."

@app.route("/", methods=["GET","POST"])
def home():
    result = ""
    if request.method == "POST":
        file = request.files["photo"]
        img = Image.open(file).convert("RGB").resize((224,224))
        arr = np.expand_dims(np.array(img), axis=0)
        pred = model.predict(arr)[0]
        i = np.argmax(pred)
        name = labels[i]
        result = f'''<div class="result"><h2>🌿 {name}</h2>
        <p><b>Confidence:</b> {pred[i]*100:.1f}%</p>
        <p>{info.get(name, default)}</p></div>'''
    return f'''
    <style>
    body{{font-family:Arial;background:linear-gradient(135deg,#d8f3dc,#95d5b2);
    text-align:center;padding:40px}}
    .card{{background:white;max-width:500px;margin:auto;padding:30px;
    border-radius:20px;box-shadow:0 10px 30px rgba(0,0,0,.2)}}
    h1{{color:#1b4332}} button{{background:#2d6a4f;color:white;border:0;
    padding:12px 25px;border-radius:10px;font-size:16px;cursor:pointer}}
    .result{{background:#d8f3dc;padding:15px;border-radius:15px;margin-top:20px}}
    </style>
    <div class="card"><h1>🌿 Medicinal Plant Detector</h1>
    <p>Upload a plant photo, AI will identify it</p>
    <form method="post" enctype="multipart/form-data">
    <input type="file" name="photo" required><br><br>
    <button>Check Plant</button></form>{result}</div>'''

import os
app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))