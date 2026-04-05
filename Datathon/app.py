"""
Hackstreet Boys — Backend API
Run: pip install flask flask-cors transformers torch
Then: python app.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import os

app = Flask(__name__)
CORS(app)

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_PATH = "./t5_cyber_solution_model"   # <-- point to your saved model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading Hackstreet Boys model from: {MODEL_PATH}")
print(f"Device: {DEVICE}")

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

print("Model loaded and ready.")

# ── Sample attack library ─────────────────────────────────────────────────────
SAMPLE_ATTACKS = [
    {"id":1,"title":"SQL Injection via Login Form","category":"Web Application Security","attack_type":"SQL Injection","target_type":"Web Server / Database","vulnerability":"Unsanitized user input in authentication query","mitre":"T1190","detection":"WAF alerts, anomalous DB query logs","solution":"Parameterized queries, input validation, WAF deployment, least-privilege DB accounts","severity":"High"},
    {"id":2,"title":"Spear Phishing — Executive Impersonation","category":"Social Engineering","attack_type":"Phishing","target_type":"Corporate Employees","vulnerability":"Lack of email authentication (DMARC/SPF)","mitre":"T1566.001","detection":"Email gateway filtering, user-reported suspicious emails","solution":"DMARC enforcement, security awareness training, MFA, email sandboxing","severity":"Critical"},
    {"id":3,"title":"Ransomware via RDP Brute Force","category":"Ransomware","attack_type":"Brute Force + Ransomware Deployment","target_type":"Windows Endpoints / File Servers","vulnerability":"Exposed RDP port, weak credentials","mitre":"T1110, T1486","detection":"Failed login spikes, IDS alerts, file system entropy monitoring","solution":"Disable public RDP, enforce MFA, implement EDR, offline backups, network segmentation","severity":"Critical"},
    {"id":4,"title":"Insider Data Exfiltration","category":"Insider Threat","attack_type":"Unauthorized Data Access & Exfiltration","target_type":"Internal File Systems / Cloud Storage","vulnerability":"Excessive user permissions, no DLP controls","mitre":"T1078, T1048","detection":"UEBA anomaly detection, DLP alerts, access log review","solution":"Least privilege enforcement, DLP tools, UEBA deployment, offboarding checklists","severity":"High"},
    {"id":5,"title":"DDoS via Botnet Amplification","category":"Network Security","attack_type":"Distributed Denial of Service","target_type":"Public Web Infrastructure","vulnerability":"No rate limiting, open DNS/NTP reflectors","mitre":"T1498","detection":"Traffic volume anomalies, ISP alerts, CDN dashboards","solution":"CDN with DDoS scrubbing, rate limiting, anycast routing, upstream filtering","severity":"Medium"},
    {"id":6,"title":"Adversarial ML Model Poisoning","category":"AI/ML Security","attack_type":"Training Data Poisoning","target_type":"ML Pipeline / Training Infrastructure","vulnerability":"Unvalidated training data sources","mitre":"T1565","detection":"Model performance drift monitoring, data provenance tracking","solution":"Data validation pipelines, adversarial training, model monitoring, input sanitization","severity":"High"},
    {"id":7,"title":"Supply Chain Compromise via Third-Party Library","category":"Cloud Security","attack_type":"Supply Chain Attack","target_type":"CI/CD Pipeline / Dependencies","vulnerability":"Unverified third-party packages, no dependency pinning","mitre":"T1195.001","detection":"Dependency scanning alerts, SIEM pipeline anomalies","solution":"Pin dependency versions, private registry, code signing, SCA tooling","severity":"Critical"},
    {"id":8,"title":"IoT Botnet via Default Credentials","category":"IoT Security","attack_type":"Default Credential Exploitation","target_type":"IoT Devices","vulnerability":"Factory-default credentials not changed post-deployment","mitre":"T1078.001","detection":"Unusual outbound traffic, C2 domain blocklists","solution":"Force password change on first boot, disable Telnet, segment IoT onto dedicated VLAN","severity":"High"},
    {"id":9,"title":"Satellite Ground Station Spoofing","category":"Satellite Infrastructure","attack_type":"Signal Spoofing","target_type":"Satellite Ground Control Systems","vulnerability":"Unauthenticated signal reception, no GPS validation","mitre":"T1498","detection":"Signal anomaly detection, cross-reference with orbital data","solution":"Signal authentication, multi-constellation GNSS, anti-spoofing firmware","severity":"Critical"},
    {"id":10,"title":"Credential Stuffing via Leaked Database","category":"Web Application Security","attack_type":"Credential Stuffing","target_type":"Consumer Web Applications","vulnerability":"No MFA, no rate limiting, password reuse","mitre":"T1110.004","detection":"Login failure spikes, geographically anomalous sessions","solution":"MFA, login rate limiting, HaveIBeenPwned integration, anomalous session alerts","severity":"Medium"},
]

# ── Prompt builder — mirrors training format from datathon.py ─────────────────
def build_prompt(data: dict) -> str:
    return (
        f"title: {data.get('title', '')} "
        f"category: {data.get('category', '')} "
        f"description: {data.get('scenario', '')} "
        f"attack steps: {data.get('attack_steps', '')} "
        f"target: {data.get('target_type', '')} "
        f"vulnerability: {data.get('vulnerability', '')} "
        f"mitre: {data.get('mitre', '')} "
        f"detection: {data.get('detection', '')}"
    )

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "online", "model": "Hackstreet Boys-t5", "device": DEVICE})

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    prompt = build_prompt(data)
    inputs = tokenizer(
        prompt, return_tensors="pt",
        max_length=512, truncation=True, padding=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_length=128,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=2
        )

    solution = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return jsonify({"solution": solution, "prompt_length": len(prompt)})

@app.route("/api/attacks", methods=["GET"])
def get_attacks():
    category = request.args.get("category", "")
    severity = request.args.get("severity", "")
    results = SAMPLE_ATTACKS
    if category:
        results = [a for a in results if category.lower() in a["category"].lower()]
    if severity:
        results = [a for a in results if a["severity"].lower() == severity.lower()]
    return jsonify(results)

@app.route("/api/attacks/<int:attack_id>", methods=["GET"])
def get_attack(attack_id):
    attack = next((a for a in SAMPLE_ATTACKS if a["id"] == attack_id), None)
    if not attack:
        return jsonify({"error": "Not found"}), 404
    return jsonify(attack)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
