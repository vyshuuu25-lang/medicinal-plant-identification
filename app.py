from flask import Flask, request
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
model = None
def get_model(arr):
    global model
    if model is None:
        from ai_edge_litert.interpreter import Interpreter
        model = Interpreter(model_path="plant_model.tflite")
        model.allocate_tensors()
    input_details = model.get_input_details()[0]
    output_details = model.get_output_details()[0]
    x = arr.astype(input_details["dtype"])
    model.set_tensor(input_details["index"], x)
    model.invoke()
    return model.get_tensor(output_details["index"])[0]
 labels = open("labels.txt").read().splitlines()

info = {
 "Tulsi": "Shardi, kemmu mattu jvara ge use aagutte. Immunity hechisutte.",
 "AloeVera": "Skin burn, mudi mattu hotte uri ge use aagutte.",
 "Neem": "Skin allergy, hakki mattu rakta shuddhi ge use aagutte.",
 "Amla": "Vitamin C jasthi ide. Mudi mattu kannige olleyadu.",
 "Mint": "Hotte novu mattu ajirna ge use aagutte.",
}
default = "Idu ondhu medicinal plant, aushadhi tayarisoke use aagutte."

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""; i=0; pred=[0]*10
    if request.method == "POST":
        file = request.files["photo"]
        img = Image.open(file).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(img), axis=0)
        pred = get_model(arr)
        i = int(np.argmax(pred))
        name = labels[i]
        result = f"""
<div class="result">
          <h2>✅ {name}</h2>
          <p><b>Confidence:</b> {pred[i]*100:.1f}%</p>
          <div class="bar"><span style="width:{pred[i]*100:.0f}%"></span></div>
          <p>{info.get(name, default)}</p>
        </div>"""

    return """
<!DOCTYPE html><html><head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Medicinal Plant Identification</title>
<style>
*{box-sizing:border-box;margin:0;font-family:Arial,sans-serif}
body{background:#030805;color:white;min-height:100vh;overflow-x:hidden}
body:before{content:"";position:fixed;inset:0;background:
radial-gradient(circle at 80% 35%,#14532d88,transparent 35%),
radial-gradient(circle at 10% 90%,#16653455,transparent 30%)}
nav{position:relative;display:flex;justify-content:space-between;align-items:center;
padding:20px 5%;border-bottom:1px solid #ffffff18}
.logo{font-size:22px;font-weight:bold}.logo span{color:#8ee63f}
.links{display:flex;gap:32px;color:#ddd}.links b{color:#8ee63f}
.btn{background:#a6f750;color:#061206;padding:12px 22px;border-radius:12px;font-weight:bold}
main{position:relative;display:grid;grid-template-columns:1.05fr .95fr;gap:60px;
align-items:center;padding:55px 7% 35px;max-width:1500px;margin:auto}
.badge{display:inline-block;border:1px solid #8ee63f66;border-radius:30px;
padding:8px 15px;color:#c8ffb0;font-size:13px;letter-spacing:1px}
h1{font-size:72px;line-height:1.02;margin:22px 0}
h1 span{color:#69e65a;display:block}
.sub{color:#cbd5cb;font-size:19px;line-height:1.6;max-width:620px}
.upload{margin-top:32px;background:#0a120cd9;border:1px solid #ffffff22;
border-radius:22px;padding:24px;box-shadow:0 25px 60px #0009}
.drop{border:2px dashed #ffffff33;border-radius:18px;padding:34px;text-align:center}
.icon{font-size:42px}.drop p{color:#aaa;margin:10px}
input{width:100%;padding:14px;background:#111c13;border-radius:12px;color:white}
.check{width:100%;margin-top:18px;padding:17px;border:0;border-radius:14px;
background:linear-gradient(90deg,#159947,#57d93d);font-size:18px;font-weight:bold;cursor:pointer}
.trust{display:flex;justify-content:space-between;color:#b7c4b7;margin-top:18px;font-size:14px}
.result{margin-top:20px;background:#0d2b16;border:1px solid #69e65a66;
padding:20px;border-radius:18px;line-height:1.6}
.bar{height:9px;background:#ffffff22;border-radius:20px;margin:12px 0;overflow:hidden}
.bar span{display:block;height:100%;background:#8ee63f}
.plantwrap{position:relative}
.plant{width:100%;height:650px;object-fit:cover;border-radius:45px;
border:1px solid #8ee63f55;box-shadow:0 30px 80px #000}
.card{position:absolute;background:#07130bd9;backdrop-filter:blur(12px);
border:1px solid #ffffff2a;border-radius:18px;padding:18px}
.scan{top:55px;right:-18px}.scan b{color:#8ee63f}
.props{top:245px;right:-35px;width:190px}
.aloe{left:-45px;bottom:65px;width:280px}
.aloe small{color:#aaa}.tags{margin-top:12px}
.tags span{border:1px solid #ffffff33;padding:6px 9px;border-radius:20px;font-size:12px}
.bottom{position:relative;max-width:1500px;margin:auto;padding:10px 7% 45px;
display:grid;grid-template-columns:repeat(4,1fr);gap:18px}
.feature{background:#0a120c;border:1px solid #ffffff1c;border-radius:18px;padding:22px}
.feature h3{margin-bottom:8px}.feature p{color:#aab8aa;line-height:1.5}
@media(max-width:900px){
.links{display:none}main{grid-template-columns:1fr;padding-top:35px}
h1{font-size:48px}.plant{height:430px}.aloe{left:10px}.props{right:10px}
.scan{right:10px}.bottom{grid-template-columns:1fr 1fr}.trust{gap:8px;flex-wrap:wrap}}
</style></head><body>

<nav>
<div class="logo">🌿 Medicinal Plant<br><span>Identification</span></div>
<div class="links"><b>Home</b><span>Identify</span><span>Plant Database</span>
<span>Medicinal Uses</span><span>About</span></div>
<div class="btn">Get Started →</div>
</nav>

<main>
<section>
<div class="badge">● AI-POWERED • DARK MODERN</div>
<h1>Medicinal Plant <span>Identification</span></h1>
<p class="sub">Identify healing plants instantly from a photo. Get scientific name,
medicinal properties, uses & safety guidance — powered by AI.</p>

<form class="upload" method="post" enctype="multipart/form-data">
<h3>🌿 Upload Plant Image</h3>
<p style="color:#999;margin:7px 0 18px">JPG, PNG or WEBP • Max 10MB</p>
<div class="drop">
<div class="icon">🖼️</div>
<h3>Drag & drop your plant image here</h3>
<p>or browse from your device</p>
<input type="file" name="photo" accept="image/*" required>
</div>
<button class="check">🔍 Check Plant →</button>
<div class="trust"><span>🛡️ Accurate AI</span><span>🌿 5000+ Plants</span>
<span>🔒 Private & Secure</span></div>
""" + result + """
</form>
</section>

<section class="plantwrap">
<img class="plant" src="https://images.unsplash.com/photo-1509423350716-97f9360b4e09?auto=format&fit=crop&w=1000&q=80">
<div class="card scan">⌗ Leaf Scan<br><b>98.6% Match</b></div>
<div class="card props">🌿<br><b>Medicinal Properties</b><br><br>━━━━━━<br>━━━━</div>
<div class="card aloe"><h2>✅ Aloe Vera</h2><small>Aloe barbadensis</small>
<div class="tags"><span>Skin Care</span> <span>Healing</span> <span>Anti-inflammatory</span></div></div>
</section>
</main>

<section class="bottom">
<div class="feature"><h3>🌱 Tulsi</h3><p>Ocimum tenuiflorum</p></div>
<div class="feature"><h3>💜 Lavender</h3><p>Lavandula angustifolia</p></div>
<div class="feature"><h3>⚡ Instant Identification</h3><p>Get results in seconds with AI vision.</p></div>
<div class="feature"><h3>📖 How It Works</h3><p>Upload → AI Analyzes → Get Results</p></div>
</section>
</body></html>"""

if __name__ == "__main__":
 app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
