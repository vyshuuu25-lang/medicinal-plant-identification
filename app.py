from flask import Flask, request
import numpy as np
from PIL import Image
import os, io, time, html, secrets
from collections import defaultdict

app = Flask(__name__)

# ===== CYBER SECURITY SETTINGS =====
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", secrets.token_hex(32))
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 20_000_000
requests_log = defaultdict(list)

@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: https://images.unsplash.com; "
        "style-src 'unsafe-inline'; script-src 'none'; frame-ancestors 'none'"
    )
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response

def rate_limit_ok():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0]
    now = time.time()
    requests_log[ip] = [t for t in requests_log[ip] if now - t < 60]
    if len(requests_log[ip]) >= 10:
        return False
    requests_log[ip].append(now)
    return True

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
 "Tulsi": "Used for cold, cough and fever. It helps improve immunity.",
 "AloeVera": "Used for skin burns, hair care and acidity.",
 "Neem": "Used for skin allergy, itching and blood purification.",
 "Amla": "Rich in Vitamin C. It is good for hair and eyes.",
 "Mint": "Used for stomach pain and indigestion.",
 "Turmeric": "Used for wounds, inflammation and immunity. It has antiseptic properties.",
    "Ashwagandha": "Used for stress,weakness and sleep.It helps improve strength and immunity.",
    "Shatavari": "Used for women's health,weakness and digestion. It helps improve strengt and immunity.",
    "Brahmi": "Used for memory,concentration and stress. It helps improve brain health.",
    "CurryLeaves": "Used for hair growth,digestion and diabetes. It is rich in iron and vitamins.",
    "Ginger": "Used for cold, cough, nausea and digestion. It helps reduceinflammation.",
    "Hibiscus": "Used for hair growth, bloodpressure and skin health.",
}
default = "This is a medicinal plant used in the preparation of traditional medicine."

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        try:
            if not rate_limit_ok():
                raise ValueError("Too many requests. Please wait 1 minute and try again.")
            file = request.files.get("photo")
            if not file or not file.filename:
                raise ValueError("Please select a photo first.")
            ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
            if ext not in ALLOWED_EXTENSIONS:
                raise ValueError("Please upload only a JPG, PNG or WEBP photo.")
            data = file.read(app.config["MAX_CONTENT_LENGTH"] + 1)
            if len(data) > app.config["MAX_CONTENT_LENGTH"]:
                raise ValueError("The photo must be smaller than 10MB.")
            check = Image.open(io.BytesIO(data))
            if check.format not in ALLOWED_FORMATS:
                raise ValueError("Please upload a valid photo.")
            check.verify()
            img = Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224))
            arr = np.expand_dims(np.array(img), axis=0)
            pred = get_model(arr)
            i = int(np.argmax(pred))
            name = labels[i]
            confidence = max(0, min(100, float(pred[i] * 100)))
            result = f"""
<div class="result">
          <h2>✅ {html.escape(name)}</h2>
          <p><b>Confidence:</b> {confidence:.1f}%</p>
          <div class="bar"><span style="width:{confidence:.0f}%"></span></div>
          <p>{html.escape(info.get(name, default))}</p>
          <p>🔒 Your photo was processed securely and was not saved.</p>
        </div>"""
        except ValueError as e:
            result = f'<div class="result"><h2>⚠️ {html.escape(str(e))}</h2></div>'
        except Exception:
            result = '<div class="result"><h2>⚠️ The photo could not be processed. Please try another photo.</h2></div>'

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
<div class="badge">● AI-POWERED • SECURE • CLOUD</div>
<h1>Medicinal Plant <span>Identification</span></h1>
<p class="sub">Identify healing plants instantly from a photo. Get medicinal
properties and uses — powered by AI, Cloud Computing and Cyber Security.</p>
<form class="upload" method="post" enctype="multipart/form-data">
<h3>🌿 Upload Plant Image</h3>
<p style="color:#999;margin:7px 0 18px">JPG, PNG or WEBP • Max 10MB</p>
<div class="drop">
<div class="icon">🖼️</div>
<h3>Drag & drop your plant image here</h3>
<p>or browse from your device</p>
<input type="file" name="photo" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" required>
</div>
<button class="check">🔍 Check Plant →</button>
<div class="trust"><span>🛡️ Accurate AI</span><span>☁️ Cloud Hosted</span>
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
<div class="feature"><h3>🤖 AI / ML</h3><p>The TFLite model identifies the plant from its photo.</p></div>
<div class="feature"><h3>☁️ Cloud Computing</h3><p>The website is hosted live on the Render cloud platform.</p></div>
<div class="feature"><h3>🔒 Cyber Security</h3><p>Secure upload, rate limiting, security headers and HTTPS protection.</p></div>
<div class="feature"><h3>📖 How It Works</h3><p>Upload → AI Analyzes → Get Results</p></div>
</section>
</body></html>"""

@app.errorhandler(413)
def too_large(e):
    return "The photo must be smaller than 10MB.", 413

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
