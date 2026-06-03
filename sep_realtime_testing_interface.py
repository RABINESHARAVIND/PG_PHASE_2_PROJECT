# ============================================================================
# REAL-TIME SEP PREDICTOR - Testing Interface with Sample Data
# Complete workflow: Download samples → Load model → Make predictions → Display UI
# ============================================================================

import os
import json
import time
import requests
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from PIL import Image
import io

print("="*80)
print("SEP PREDICTOR - REAL-TIME TESTING INTERFACE")
print("="*80)

# ============================================================================
# SECTION 1: DOWNLOAD SAMPLE DATA FROM NASA APIs
# ============================================================================

def download_sample_sep_events(num_samples=10):
    """Download real SEP events from NASA DONKI API."""
    print(f"\n[STEP 1] Downloading {num_samples} real SEP events from NASA DONKI...")
    
    url = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/SEP"
    params = {
        'startDate': '2023-01-01',
        'endDate': '2024-12-31'
    }
    
    try:
        resp = requests.get(url, params=params, timeout=30)
        events = resp.json()[:num_samples]
        
        sample_data = []
        for i, ev in enumerate(events):
            try:
                event_time = datetime.strptime(ev['eventTime'], "%Y-%m-%dT%H:%MZ")
                sample_data.append({
                    'event_id': i + 1,
                    'event_time': event_time.isoformat(),
                    'intensity': ev.get('intensity', 'Unknown'),
                    'location': ev.get('location', ''),
                    'source_region': ev.get('sourceRegion', ''),
                    'active_region_num': ev.get('activeRegionNum', 'N/A')
                })
            except:
                continue
        
        print(f"✓ Downloaded {len(sample_data)} SEP events")
        return sample_data
    
    except Exception as e:
        print(f"⚠ Error downloading events: {e}")
        return []

def download_sample_images(event_time: datetime, output_dir="sample_data"):
    """Download HMI & AIA images for a given event time."""
    os.makedirs(output_dir, exist_ok=True)
    
    images = {}
    
    # Download HMI Magnetogram
    print(f"  Downloading HMI magnetogram...")
    try:
        date_str = event_time.strftime('%Y-%m-%dT%H:%M:%SZ')
        payload = {
            'date': date_str,
            'observatory': 'SDO',
            'instrument': 'HMI',
            'detector': 'HMI',
            'jpip': 'false'
        }
        
        resp = requests.get("https://api.helioviewer.org/v2/getJP2Image/", 
                           params=payload, timeout=30)
        data = resp.json()
        
        if 'jp2' in data and data['jp2']:
            img_resp = requests.get(data['jp2'], timeout=30)
            with open(f"{output_dir}/hmi_magnetogram_{event_time.strftime('%Y%m%d_%H%M')}.jpg", 'wb') as f:
                f.write(img_resp.content)
            images['HMI'] = f"hmi_magnetogram_{event_time.strftime('%Y%m%d_%H%M')}.jpg"
            print(f"    ✓ HMI magnetogram saved")
    except Exception as e:
        print(f"    ⚠ HMI download failed: {e}")
    
    # Download AIA 193Å
    print(f"  Downloading AIA 193Å EUV...")
    try:
        date_str = event_time.strftime('%Y-%m-%dT%H:%M:%SZ')
        payload = {
            'date': date_str,
            'observatory': 'SDO',
            'instrument': 'AIA',
            'detector': 'AIA',
            'measurement': '193',
            'jpip': 'false'
        }
        
        resp = requests.get("https://api.helioviewer.org/v2/getJP2Image/", 
                           params=payload, timeout=30)
        data = resp.json()
        
        if 'jp2' in data and data['jp2']:
            img_resp = requests.get(data['jp2'], timeout=30)
            with open(f"{output_dir}/aia_193_{event_time.strftime('%Y%m%d_%H%M')}.jpg", 'wb') as f:
                f.write(img_resp.content)
            images['AIA'] = f"aia_193_{event_time.strftime('%Y%m%d_%H%M')}.jpg"
            print(f"    ✓ AIA 193Å saved")
    except Exception as e:
        print(f"    ⚠ AIA download failed: {e}")
    
    return images

# ============================================================================
# SECTION 2: MODEL LOADER
# ============================================================================

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, 
                         dilation=dilation_size, padding=(kernel_size-1)*dilation_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class ProductionSolarFlareNet(nn.Module):
    def __init__(self, seq_len=24, num_modalities=2):
        super().__init__()
        
        self.cnns = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            ) for _ in range(num_modalities)
        ])
        
        self.tcn = TemporalConvNet(
            num_inputs=128 * num_modalities,
            num_channels=[256, 256, 256],
            kernel_size=3,
            dropout=0.2
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
        
        self.intensity_predictor = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 3)
        )
        
        self.seq_len = seq_len
    
    def forward(self, x_list):
        B = x_list[0].shape[0]
        T = x_list[0].shape[1]
        
        features = []
        for m_idx, xm in enumerate(x_list):
            xm = xm.view(B * T, 1, xm.shape[3], xm.shape[4])
            feat = self.cnns[m_idx](xm)
            feat = feat.view(B, T, -1)
            features.append(feat)
        
        fused = torch.cat(features, dim=2)
        
        tcn_in = fused.permute(0, 2, 1)
        tcn_out = self.tcn(tcn_in)
        tcn_out = tcn_out.permute(0, 2, 1)
        
        trans_out = self.transformer(tcn_out)
        pooled = trans_out.mean(dim=1)
        
        logits = self.classifier(pooled)
        intensity_logits = self.intensity_predictor(pooled)
        
        return {
            'logit': logits.squeeze(-1),
            'prob': torch.sigmoid(logits.squeeze(-1)),
            'intensity_logits': intensity_logits
        }

def load_pretrained_model(model_path="production_sep_predictor.pt", device=torch.device('cpu')):
    """Load trained model."""
    print(f"\n[STEP 2] Loading pretrained model...")
    
    try:
        model = ProductionSolarFlareNet(seq_len=24, num_modalities=2).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"✓ Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        print(f"⚠ Error loading model: {e}")
        print(f"  Make sure {model_path} exists in the current directory")
        return None

# ============================================================================
# SECTION 3: REAL-TIME PREDICTION
# ============================================================================

def load_and_preprocess_image(image_path, img_size=256):
    """Load and preprocess an image file."""
    try:
        img = Image.open(image_path)
        if img.mode in ('RGB', 'RGBA'):
            img = img.convert('L')
        
        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
        img_np = np.array(img, dtype=np.float32)
        
        if img_np.max() > 0:
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        
        tensor = torch.tensor(img_np).unsqueeze(0)
        return tensor
    except Exception as e:
        print(f"⚠ Error loading image {image_path}: {e}")
        return None

def predict_sep_event(model, hmi_image_path, aia_image_path, device):
    """Make prediction on a real SEP event."""
    print(f"\n[STEP 3] Making prediction...")
    
    try:
        # Load images
        hmi = load_and_preprocess_image(hmi_image_path)
        aia = load_and_preprocess_image(aia_image_path)
        
        if hmi is None or aia is None:
            print("⚠ Failed to load one or both images")
            return None
        
        # Simulate sequence (in real deployment, you'd have 24 timesteps)
        # For demo, we replicate the frame
        hmi_seq = hmi.unsqueeze(0).repeat(24, 1, 1, 1).unsqueeze(0)  # (1, 24, 1, 256, 256)
        aia_seq = aia.unsqueeze(0).repeat(24, 1, 1, 1).unsqueeze(0)
        
        hmi_seq = hmi_seq.to(device)
        aia_seq = aia_seq.to(device)
        
        # Predict
        with torch.no_grad():
            with autocast(dtype=torch.float16):
                out = model([hmi_seq, aia_seq])
        
        prob = out['prob'].item()
        intensity_logits = out['intensity_logits'].cpu().numpy()[0]
        intensity_probs = np.softmax(intensity_logits, axis=0)
        
        intensity_map = {0: 'Low (S1-S2)', 1: 'Medium (S3-S4)', 2: 'High (S5)'}
        predicted_intensity = intensity_map[np.argmax(intensity_probs)]
        
        return {
            'sep_probability': prob,
            'event_likelihood': 'HIGH RISK' if prob > 0.7 else ('MEDIUM RISK' if prob > 0.4 else 'LOW RISK'),
            'predicted_intensity': predicted_intensity,
            'intensity_probabilities': {
                'Low': float(intensity_probs[0]),
                'Medium': float(intensity_probs[1]),
                'High': float(intensity_probs[2])
            }
        }
    
    except Exception as e:
        print(f"⚠ Prediction error: {e}")
        return None

# ============================================================================
# SECTION 4: INTERACTIVE TESTING INTERFACE
# ============================================================================

def generate_html_report(event_data, prediction_result, images_dir="sample_data"):
    """Generate HTML report for visualization."""
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SEP Event Prediction Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            h1 { color: #333; border-bottom: 3px solid #FF6B35; padding-bottom: 10px; }
            .event-info { background: #E8F4F8; padding: 15px; border-radius: 5px; margin: 15px 0; }
            .prediction { background: #FFF3E0; padding: 15px; border-radius: 5px; margin: 15px 0; border-left: 5px solid #FF6B35; }
            .high-risk { background: #FFEBEE; border-left-color: #C62828; }
            .medium-risk { background: #FFF3E0; border-left-color: #E65100; }
            .low-risk { background: #E8F5E9; border-left-color: #2E7D32; }
            .metric { display: inline-block; margin: 10px 20px 10px 0; }
            .metric-label { font-weight: bold; color: #666; }
            .metric-value { font-size: 24px; color: #FF6B35; font-weight: bold; }
            .probability-bar { width: 300px; height: 20px; background: #ddd; border-radius: 10px; overflow: hidden; margin: 5px 0; }
            .probability-fill { height: 100%; background: linear-gradient(90deg, #2E7D32, #FF6B35); }
            table { width: 100%; border-collapse: collapse; margin: 15px 0; }
            th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
            th { background-color: #f8f9fa; font-weight: bold; }
            .image-container { margin: 20px 0; }
            .image-item { display: inline-block; margin: 10px; text-align: center; }
            img { max-width: 300px; border-radius: 5px; box-shadow: 0 2px 4px rgba(0,0,0,0.2); }
            .footer { margin-top: 20px; padding-top: 20px; border-top: 1px solid #ddd; color: #666; font-size: 12px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌞 Solar Energetic Particle (SEP) Event Prediction Report</h1>
            
            <div class="event-info">
                <h2>Event Information</h2>
                <table>
                    <tr>
                        <td><strong>Event ID:</strong></td>
                        <td>{event_id}</td>
                    </tr>
                    <tr>
                        <td><strong>Event Time:</strong></td>
                        <td>{event_time}</td>
                    </tr>
                    <tr>
                        <td><strong>Intensity:</strong></td>
                        <td>{intensity}</td>
                    </tr>
                    <tr>
                        <td><strong>Location:</strong></td>
                        <td>{location}</td>
                    </tr>
                    <tr>
                        <td><strong>Active Region:</strong></td>
                        <td>{active_region}</td>
                    </tr>
                </table>
            </div>
            
            <div class="prediction {risk_class}">
                <h2>🔮 Prediction Results</h2>
                
                <div class="metric">
                    <div class="metric-label">SEP Event Probability</div>
                    <div class="metric-value">{sep_prob:.1%}</div>
                </div>
                
                <div class="metric">
                    <div class="metric-label">Risk Level</div>
                    <div class="metric-value" style="color: {risk_color};">{risk_level}</div>
                </div>
                
                <div class="metric">
                    <div class="metric-label">Predicted Intensity</div>
                    <div class="metric-value">{predicted_intensity}</div>
                </div>
                
                <h3>Intensity Probability Distribution</h3>
                <p><strong>Low (S1-S2):</strong> {int_low:.1%}</p>
                <div class="probability-bar"><div class="probability-fill" style="width: {int_low_pct}%;"></div></div>
                
                <p><strong>Medium (S3-S4):</strong> {int_med:.1%}</p>
                <div class="probability-bar"><div class="probability-fill" style="width: {int_med_pct}%;"></div></div>
                
                <p><strong>High (S5):</strong> {int_high:.1%}</p>
                <div class="probability-bar"><div class="probability-fill" style="width: {int_high_pct}%;"></div></div>
            </div>
            
            <div class="image-container">
                <h2>📡 Solar Images Used for Prediction</h2>
                <div class="image-item">
                    <h3>HMI Magnetogram</h3>
                    <img src="{hmi_image}" alt="HMI Magnetogram">
                </div>
                <div class="image-item">
                    <h3>AIA 193Å EUV</h3>
                    <img src="{aia_image}" alt="AIA 193Å">
                </div>
            </div>
            
            <div class="footer">
                <p><strong>Disclaimer:</strong> This prediction is based on the trained CNN-TCN-Transformer model. For operational forecasting, consult official NOAA/SWPC forecasts.</p>
                <p>Generated: {generated_time}</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    # Determine risk class and color
    prob = prediction_result['sep_probability']
    if prob > 0.7:
        risk_class = 'high-risk'
        risk_color = '#C62828'
    elif prob > 0.4:
        risk_class = 'medium-risk'
        risk_color = '#E65100'
    else:
        risk_class = 'low-risk'
        risk_color = '#2E7D32'
    
    # Format HTML
    html = html.format(
        event_id=event_data['event_id'],
        event_time=event_data['event_time'],
        intensity=event_data['intensity'],
        location=event_data['location'],
        active_region=event_data['active_region_num'],
        sep_prob=prediction_result['sep_probability'],
        risk_level=prediction_result['event_likelihood'],
        predicted_intensity=prediction_result['predicted_intensity'],
        int_low=prediction_result['intensity_probabilities']['Low'],
        int_low_pct=int(prediction_result['intensity_probabilities']['Low'] * 100),
        int_med=prediction_result['intensity_probabilities']['Medium'],
        int_med_pct=int(prediction_result['intensity_probabilities']['Medium'] * 100),
        int_high=prediction_result['intensity_probabilities']['High'],
        int_high_pct=int(prediction_result['intensity_probabilities']['High'] * 100),
        hmi_image=f"{images_dir}/{event_data.get('hmi_image', 'N/A')}",
        aia_image=f"{images_dir}/{event_data.get('aia_image', 'N/A')}",
        risk_class=risk_class,
        risk_color=risk_color,
        generated_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    )
    
    return html

# ============================================================================
# MAIN TESTING WORKFLOW
# ============================================================================

def main():
    print("\n" + "="*80)
    print("STEP-BY-STEP REAL-TIME TESTING WORKFLOW")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n✓ Using device: {device}")
    
    # Step 1: Download sample events
    print("\n" + "="*80)
    sample_events = download_sample_sep_events(num_samples=3)
    
    if not sample_events:
        print("⚠ No events downloaded. Using demo data.")
        sample_events = [
            {
                'event_id': 1,
                'event_time': (datetime.now() - timedelta(days=5)).isoformat(),
                'intensity': 'S3',
                'location': 'N10W50',
                'source_region': 'AR3089',
                'active_region_num': '13089'
            }
        ]
    
    # Step 2: Download images for each event
    print("\n" + "="*80)
    print("[STEP 1.5] Downloading solar images...")
    for event in sample_events[:1]:  # Download for first event to save time
        print(f"\n  Event: {event['event_time']}")
        event_dt = datetime.fromisoformat(event['event_time'])
        images = download_sample_images(event_dt)
        event.update(images)
    
    # Step 3: Load model
    print("\n" + "="*80)
    model = load_pretrained_model(device=device)
    
    if model is None:
        print("\n⚠ Model not found. Create model by running training first:")
        print("   python sep_predictor_production_grade.py")
        return
    
    # Step 4: Make predictions
    print("\n" + "="*80)
    results = []
    
    for event in sample_events[:1]:  # Test on first event
        if 'HMI' not in event or 'AIA' not in event:
            print(f"\n⚠ Skipping event {event['event_id']}: Missing images")
            continue
        
        print(f"\n  Processing Event {event['event_id']}...")
        hmi_path = f"sample_data/{event['HMI']}"
        aia_path = f"sample_data/{event['AIA']}"
        
        prediction = predict_sep_event(model, hmi_path, aia_path, device)
        
        if prediction:
            results.append({
                'event': event,
                'prediction': prediction
            })
            
            print(f"\n  ✓ Prediction Results:")
            print(f"    SEP Probability: {prediction['sep_probability']:.1%}")
            print(f"    Risk Level: {prediction['event_likelihood']}")
            print(f"    Predicted Intensity: {prediction['predicted_intensity']}")
    
    # Step 5: Generate HTML report
    print("\n" + "="*80)
    if results:
        for result in results:
            html_report = generate_html_report(result['event'], result['prediction'])
            report_filename = f"sep_prediction_report_{result['event']['event_id']}.html"
            
            with open(report_filename, 'w') as f:
                f.write(html_report)
            
            print(f"✓ HTML Report saved: {report_filename}")
            print(f"  Open this file in your browser to view the interactive report")
    
    print("\n" + "="*80)
    print("✓ TESTING COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
