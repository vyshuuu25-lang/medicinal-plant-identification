from flask import Flask, request
import tensorflow as tf
import numpy as np
from PIL import Image
import base64, io

app = Flask(__name__)
model = tf.keras.models.load_model("plant_model.keras")
labels = open("labels.txt").read().splitlines()

info = {
"Tulsi": "Used for cold, cough and fever. It boosts immunity.",
"AloeVera": "Used for skin burns, hair care and stomach acidity.",
"Neem": "Used for skin allergy, itching and blood purification.",
"Mint": "Used for stomach pain and indigestion.",
"Ashwagandha": "Reduces stress, boosts energy, improves strength and immunity.",
"Turmeric": "Used for wounds, swelling and as an antiseptic. It helps reduce inflammation.",
"Ginger": "Used for cold, cough and digestion. It helps reduce inflammation.",
"Brahmi": "Used to improve memory and concentration.",
"CurryLeaves": "Good for hair, eyes and digestion.",
"Hibiscus": "Good for hair growth and helps control blood pressure."
}
default = "This is a medicinal plant used in Ayurvedic medicine."

@app.route("/", methods=["GET","POST"])
def home():
    result = ""
    photo_src = "https://images.unsplash.com/photo-1501004318641-b39e6451bec6"
    if request.method == "POST":
        file = request.files["photo"]
        img = Image.open(file).convert("RGB").resize((224,224))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        photo_src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        arr = np.expand_dims(np.array(img), axis=0)
        pred = model.predict(arr)[0]
        i = np.argmax(pred)
        name = labels[i]
        result = f'''<div class="result"><h2>🌿 {name}</h2>
        <p><b>Confidence:</b> {pred[i]*100:.1f}%</p>
        <p>{info.get(name, default)}</p></div>'''
    return f'''
    <style>
    *{{margin:0;padding:0;box-sizing:border-box;font-family:Arial}}
    body{{background:radial-gradient(circle at 80% 20%,#14532d,#020617 60%);color:white;min-height:100vh}}
    nav{{display:flex;justify-content:space-between;padding:25px 60px}}
    .logo{{font-size:24px;font-weight:bold}} .logo span{{color:#4ade80}}
    .menu{{color:#cbd5e1;word-spacing:25px}}
    .main{{display:flex;gap:60px;align-items:center;padding:40px 60px}}
    .left{{flex:1}} .right{{flex:1;position:relative}}
    .tag{{color:#4ade80;border:1px solid #166534;padding:8px 16px;border-radius:30px;display:inline-block}}
    h1{{font-size:64px;line-height:1.05;margin:25px 0}} h1 span{{color:#4ade80}}
    .sub{{color:#cbd5e1;font-size:19px;line-height:1.6}}
    .upload{{margin-top:35px;border:2px dashed #22c55e;border-radius:20px;padding:35px;text-align:center;background:#ffffff10}}
    input{{color:white;margin:15px}}
    button{{background:linear-gradient(90deg,#22c55e,#84cc16);border:0;padding:16px 35px;border-radius:30px;font-size:18px;font-weight:bold;cursor:pointer}}
    .right img{{width:100%;height:620px;object-fit:cover;border-radius:30px}}
    .badge{{position:absolute;left:25px;bottom:25px;background:#000000aa;padding:20px;border-radius:20px}}
    .result{{margin-top:25px;background:#052e16;border:1px solid #22c55e;padding:25px;border-radius:20px}}
    .result h2{{color:#4ade80;margin-bottom:10px}}
    </style>
    <nav><div class="logo">🌿 Medi<span>Plant</span> AI</div>
    <div class="menu">Home Plants About Contact</div></nav>
    <div class="main">
      <div class="left">
        <div class="tag">✦ AI Powered Plant Recognition</div>
        <h1>Medicinal Plant <span>Identification</span></h1>
        <p class="sub">Upload a plant leaf image and our AI will identify the medicinal plant and provide useful Ayurvedic information instantly.</p>
        <form class="upload" method="post" enctype="multipart/form-data">
          <h2>📷 Upload Plant Image</h2>
          <p style="color:#cbd5e1;margin-top:10px">Drag & drop or choose a leaf photo</p>
          <input type="file" name="photo" accept="image/*" required><br>
          <button>Identify Plant →</button>
        </form>
        {result}
      </div>
      <div class="right">
      <img src="{photo_src}">
        <div class="badge"><b>🌿 10+ Medicinal Plants</b><br><span style="color:#cbd5e1">Tulsi • Neem • Aloe Vera • Hibiscus</span></div>
      </div>
    </div>
    '''

if __name__ == "__main__":
    app.run(debug=True)  