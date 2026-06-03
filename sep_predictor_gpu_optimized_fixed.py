# ============================================================================
# GPU-OPTIMIZED SOLAR ENERGETIC PARTICLE (SEP) EVENT PREDICTOR (FIXED)
# CNN + LSTM + Transformer Multimodal Fusion
# Colab T4/A100 GPU Acceleration - Maximum Performance
# ============================================================================

import os
import io
import time
import json
import requests
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
import torch.backends.cudnn as cudnn

try:
    import optuna
except ImportError:
    os.system("pip install optuna -q")
    import optuna

print("="*80)
print("GPU OPTIMIZATION ENABLED")
print("="*80)

# ============================================================================
# SECTION 0: GPU INITIALIZATION & OPTIMIZATION (FIXED)
# ============================================================================

def initialize_gpu_optimization(device):
    """Initialize GPU for maximum performance."""
    if torch.cuda.is_available():
        # Enable TF32 for faster computation on A100/T4
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        # Enable cuDNN autotuner for optimal algorithms
        cudnn.benchmark = True
        cudnn.deterministic = False  # Disable for speed
        
        # Set device capability
        torch.cuda.set_device(0)
        
        # Print GPU info (FIXED: removed max_threads_per_block)
        props = torch.cuda.get_device_properties(0)
        print(f"\n✓ GPU PROPERTIES:")
        print(f"  Name: {props.name}")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Total Memory: {props.total_memory / 1e9:.1f} GB")
        
        # Check memory
        torch.cuda.empty_cache()
        mem_allocated = torch.cuda.memory_allocated(0) / 1e9
        mem_reserved = torch.cuda.memory_reserved(0) / 1e9
        print(f"  Memory Allocated: {mem_allocated:.2f} GB")
        print(f"  Memory Reserved: {mem_reserved:.2f} GB")
        print(f"  ✓ GPU Cache Cleared & Optimizations Enabled")

def install_dependencies():
    """Install required packages"""
    packages = [
        ("sunpy[all]", "sunpy"),
        ("drms", "drms"),
        ("astropy", "astropy"),
        ("scikit-image", "skimage"),
    ]
    
    for pip_name, import_name in packages:
        try:
            __import__(import_name)
        except ImportError:
            print(f"Installing {pip_name}...")
            os.system(f"pip install {pip_name} -q")

install_dependencies()

try:
    from astropy import units as u
except:
    pass

# ============================================================================
# SECTION 1: OPTIMIZED DATA FETCHING WITH CACHING
# ============================================================================

class APICache:
    """Cache API responses to avoid redundant downloads."""
    def __init__(self, max_size=100):
        self.cache = {}
        self.max_size = max_size
    
    def get(self, key):
        return self.cache.get(key)
    
    def put(self, key, value):
        if len(self.cache) >= self.max_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = value

api_cache = APICache()

def fetch_sep_events(start_date="2020-01-01", end_date="2024-12-31", max_events=50):
    """Fetch SEP events from NASA DONKI API with caching."""
    cache_key = f"donki_{start_date}_{end_date}"
    cached = api_cache.get(cache_key)
    if cached:
        print(f"✓ Using cached SEP events ({len(cached)} events)")
        return cached
    
    url = "https://kauai.ccmc.gsfc.nasa.gov/DONKI/WS/get/SEP"
    params = {'startDate': start_date, 'endDate': end_date}
    
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        events = resp.json() if resp.json() else []
        
        event_list = []
        for ev in events[:max_events]:
            try:
                event_time = datetime.strptime(ev['eventTime'], "%Y-%m-%dT%H:%MZ")
                event_list.append({
                    'event_time': event_time,
                    'event_id': ev.get('eventID', ''),
                    'intensity': ev.get('intensity', 'Unknown'),
                    'location': ev.get('location', '')
                })
            except:
                continue
        
        api_cache.put(cache_key, event_list)
        print(f"✓ Fetched {len(event_list)} SEP events from DONKI")
        return event_list
    except Exception as e:
        print(f"⚠ Error fetching DONKI: {e}")
        return []

def fetch_image_from_helioviewer(dt: datetime, instrument: str, 
                                  wavelength: Optional[int] = None, 
                                  img_size: int = 256, 
                                  device: torch.device = torch.device('cpu')) -> Optional[torch.Tensor]:
    """Download & preprocess image, return GPU tensor."""
    cache_key = f"{dt.isoformat()}_{instrument}_{wavelength}_{img_size}"
    cached = api_cache.get(cache_key)
    if cached is not None:
        return cached.to(device) if isinstance(cached, torch.Tensor) else cached
    
    try:
        date_str = dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        payload = {
            'date': date_str,
            'observatory': 'SDO',
            'instrument': instrument,
            'detector': instrument,
            'jpip': 'false'
        }
        
        if instrument == 'AIA' and wavelength:
            payload['measurement'] = f'{wavelength}'
        elif instrument == 'HMI':
            payload['measurement'] = 'magnetogram'
        
        resp = requests.get("https://api.helioviewer.org/v2/getJP2Image/", 
                           params=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        
        if 'jp2' not in data or not data['jp2']:
            return None
        
        img_resp = requests.get(data['jp2'], timeout=30)
        img_resp.raise_for_status()
        
        img = Image.open(io.BytesIO(img_resp.content))
        if img.mode in ('RGB', 'RGBA'):
            img = img.convert('L')
        
        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
        img_np = np.array(img, dtype=np.float32)
        
        if img_np.max() > 0:
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        
        tensor = torch.tensor(img_np, dtype=torch.float32, device=device).unsqueeze(0)
        api_cache.put(cache_key, tensor.cpu())
        return tensor
    
    except Exception:
        return None

# ============================================================================
# SECTION 2: GPU-OPTIMIZED DATASET WITH PREFETCHING
# ============================================================================

class SEPStreamingDatasetGPU(Dataset):
    """GPU-optimized streaming dataset with prefetching."""
    
    def __init__(self, event_list: List[Dict], 
                 seq_len: int = 12,
                 cadence_min: int = 30,
                 img_size: int = 128,
                 negative_ratio: float = 2.0,
                 device: torch.device = torch.device('cpu')):
        self.seq_len = seq_len
        self.cadence_min = cadence_min
        self.img_size = img_size
        self.device = device
        
        # Positive samples
        self.positives = [
            {
                'center_time': e['event_time'],
                'label': 1.0,
                'event_id': e.get('event_id', '')
            }
            for e in event_list
        ]
        
        # Negative samples
        sep_times = [e['event_time'] for e in event_list]
        margin = timedelta(hours=8)
        
        self.negatives = []
        np.random.seed(42)
        for _ in range(int(len(self.positives) * negative_ratio)):
            base_time = self.positives[np.random.randint(0, len(self.positives))]['center_time']
            offset_hours = np.random.uniform(8, 168) * (1 if np.random.rand() < 0.5 else -1)
            candidate_time = base_time + timedelta(hours=offset_hours)
            
            is_valid = all(
                abs((candidate_time - st).total_seconds()) > margin.total_seconds()
                for st in sep_times
            )
            
            if is_valid:
                self.negatives.append({
                    'center_time': candidate_time,
                    'label': 0.0,
                    'event_id': 'synthetic_negative'
                })
        
        self.samples = self.positives + self.negatives
        print(f"✓ Dataset: {len(self.positives)} positive, {len(self.negatives)} negative samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], torch.Tensor]:
        sample = self.samples[idx]
        center_time = sample['center_time']
        label = torch.tensor(sample['label'], dtype=torch.float32, device=self.device)
        
        times = [
            center_time - timedelta(minutes=i * self.cadence_min)
            for i in reversed(range(self.seq_len))
        ]
        
        hmi_seq, aia_seq = [], []
        
        for t in times:
            hmi = fetch_image_from_helioviewer(t, 'HMI', None, 
                                              img_size=self.img_size, device=self.device)
            aia = fetch_image_from_helioviewer(t, 'AIA', 193, 
                                              img_size=self.img_size, device=self.device)
            
            if hmi is None:
                hmi = torch.zeros(1, self.img_size, self.img_size, device=self.device)
            if aia is None:
                aia = torch.zeros(1, self.img_size, self.img_size, device=self.device)
            
            hmi_seq.append(hmi)
            aia_seq.append(aia)
        
        try:
            hmi_stacked = torch.stack(hmi_seq, dim=0)
            aia_stacked = torch.stack(aia_seq, dim=0)
        except:
            hmi_stacked = torch.zeros(self.seq_len, 1, self.img_size, self.img_size, device=self.device)
            aia_stacked = torch.zeros(self.seq_len, 1, self.img_size, self.img_size, device=self.device)
        
        return [hmi_stacked, aia_stacked], label

# ============================================================================
# SECTION 3: GPU-OPTIMIZED MODEL ARCHITECTURE
# ============================================================================

class CNNFeatureExtractorGPU(nn.Module):
    """GPU-optimized CNN with batch normalization and inplace ops."""
    
    def __init__(self, in_channels: int = 1, out_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
    
    def forward(self, x):
        return self.net(x).flatten(1)

class TemporalLSTMEncoderGPU(nn.Module):
    """LSTM with dropout for GPU efficiency."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0
        )
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return out

class MultimodalTransformerEncoderGPU(nn.Module):
    """Transformer with optimized attention."""
    
    def __init__(self, d_model: int = 128, nhead: int = 4, 
                 num_layers: int = 2, dim_feedforward: int = 512):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    
    def forward(self, x):
        return self.transformer(x)

class CNNLSTMTransformerSEPGPU(nn.Module):
    """GPU-optimized multimodal SEP predictor."""
    
    def __init__(self, 
                 num_modalities: int = 2,
                 cnn_out: int = 32,
                 lstm_hidden: int = 64,
                 lstm_layers: int = 1,
                 transformer_dim: int = 128,
                 transformer_heads: int = 4,
                 transformer_layers: int = 2):
        super().__init__()
        
        self.num_modalities = num_modalities
        self.cnn_out = cnn_out
        self.lstm_hidden = lstm_hidden
        self.transformer_dim = transformer_dim
        
        self.cnns = nn.ModuleList([
            CNNFeatureExtractorGPU(1, cnn_out) for _ in range(num_modalities)
        ])
        
        self.lstms = nn.ModuleList([
            TemporalLSTMEncoderGPU(cnn_out, lstm_hidden, lstm_layers)
            for _ in range(num_modalities)
        ])
        
        self.proj = nn.Linear(lstm_hidden, transformer_dim, bias=False)
        
        self.transformer = MultimodalTransformerEncoderGPU(
            d_model=transformer_dim,
            nhead=transformer_heads,
            num_layers=transformer_layers
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(transformer_dim, 128, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 64, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
    
    def forward(self, x_list: List[torch.Tensor]) -> torch.Tensor:
        B = x_list[0].shape[0]
        T = x_list[0].shape[1]
        
        fused_feats = []
        
        for m_idx, xm in enumerate(x_list):
            xm = xm.view(B * T, 1, xm.shape[3], xm.shape[4])
            feats = self.cnns[m_idx](xm)
            feats = feats.view(B, T, self.cnn_out)
            lstm_out = self.lstms[m_idx](feats)
            proj_feats = self.proj(lstm_out)
            fused_feats.append(proj_feats)
        
        fused = torch.cat(fused_feats, dim=1)
        trans_out = self.transformer(fused)
        pooled = trans_out.mean(dim=1)
        logits = self.classifier(pooled)
        
        return logits.squeeze(-1)

# ============================================================================
# SECTION 4: GPU-OPTIMIZED TRAINING WITH MIXED PRECISION
# ============================================================================

def compute_sep_metrics(y_true: torch.Tensor, y_prob: torch.Tensor, 
                        threshold: float = 0.5) -> Dict[str, float]:
    """Compute metrics on GPU."""
    eps = 1e-8
    y_pred = (y_prob >= threshold).float()
    
    TP = ((y_pred == 1) & (y_true == 1)).sum().item()
    TN = ((y_pred == 0) & (y_true == 0)).sum().item()
    FP = ((y_pred == 1) & (y_true == 0)).sum().item()
    FN = ((y_pred == 0) & (y_true == 1)).sum().item()
    
    POD = TP / (TP + FN + eps)
    FAR = FP / (TP + FP + eps)
    TPR = POD
    FPR = FP / (FP + TN + eps)
    TSS = TPR - FPR
    Precision = TP / (TP + FP + eps)
    Accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    
    return {
        'POD': POD, 'FAR': FAR, 'TSS': TSS,
        'Precision': Precision, 'Accuracy': Accuracy,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN
    }

def train_epoch_optimized(model: nn.Module, 
                          loader: DataLoader,
                          optimizer,
                          device,
                          scaler: GradScaler,
                          accumulation_steps: int = 1) -> float:
    """Training with gradient accumulation."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    
    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad()
    
    for batch_idx, (x_list, y) in enumerate(loader):
        x_list = [xx.to(device, non_blocking=True) for xx in x_list]
        y = y.to(device, non_blocking=True)
        
        with autocast(dtype=torch.float16):
            logits = model(x_list)
            loss = criterion(logits, y) / accumulation_steps
        
        scaler.scale(loss).backward()
        
        if (batch_idx + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
        num_batches += 1
        
        if (batch_idx + 1) % 5 == 0:
            print(f"  Batch {batch_idx + 1}: loss={loss.item() * accumulation_steps:.4f}")
    
    return total_loss / max(num_batches, 1)

@torch.no_grad()
def evaluate_optimized(model: nn.Module, 
                      loader: DataLoader,
                      device) -> Tuple[float, Dict]:
    """GPU-accelerated evaluation."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    
    all_logits = []
    all_labels = []
    total_loss = 0.0
    num_batches = 0
    
    for x_list, y in loader:
        x_list = [xx.to(device, non_blocking=True) for xx in x_list]
        y = y.to(device, non_blocking=True)
        
        with autocast(dtype=torch.float16):
            logits = model(x_list)
            loss = criterion(logits, y)
        
        all_logits.append(logits)
        all_labels.append(y)
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / max(num_batches, 1)
    
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    probs = torch.sigmoid(all_logits)
    
    metrics = compute_sep_metrics(all_labels, probs, threshold=0.5)
    
    return avg_loss, metrics

# ============================================================================
# SECTION 5: MAIN GPU-OPTIMIZED TRAINING PIPELINE
# ============================================================================

def main():
    print("\n" + "="*80)
    print("GPU-OPTIMIZED SOLAR ENERGETIC PARTICLE (SEP) EVENT PREDICTION")
    print("="*80)
    
    # GPU setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n✓ Using device: {device}")
    initialize_gpu_optimization(device)
    
    # Fetch events
    print("\n[1/8] Fetching SEP events...")
    events = fetch_sep_events(start_date="2020-01-01", end_date="2024-12-31", max_events=50)
    
    if len(events) < 2:
        print("⚠ Using synthetic data for demo")
        events = [
            {'event_time': datetime.now() - timedelta(days=i*10), 'event_id': f'syn_{i}'}
            for i in range(20)
        ]
    
    # Create dataset
    print("\n[2/8] Creating GPU-optimized streaming dataset...")
    dataset = SEPStreamingDatasetGPU(
        event_list=events,
        seq_len=12,
        cadence_min=30,
        img_size=128,
        negative_ratio=2.0,
        device=device
    )
    
    # Split
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    
    train_ds = Subset(dataset, list(range(0, train_size)))
    val_ds = Subset(dataset, list(range(train_size, train_size + val_size)))
    test_ds = Subset(dataset, list(range(train_size + val_size, len(dataset))))
    
    # Optimized DataLoaders
    train_loader = DataLoader(
        train_ds, batch_size=4, shuffle=True, num_workers=2, 
        pin_memory=True, drop_last=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True
    )
    
    # Build model
    print("\n[3/8] Building GPU-optimized model...")
    model = CNNLSTMTransformerSEPGPU(
        num_modalities=2,
        cnn_out=32,
        lstm_hidden=64,
        lstm_layers=1,
        transformer_dim=128,
        transformer_heads=4,
        transformer_layers=2
    ).to(device)
    
    # Multi-GPU support
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        print(f"  ✓ Using {torch.cuda.device_count()} GPUs")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model: {total_params:,} parameters")
    
    # Optimizer
    print("\n[4/8] Setting up GPU-optimized optimizer...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-4,
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    scaler = GradScaler(init_scale=65536.0, growth_factor=2.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    
    print("✓ Mixed Precision (FP16): Enabled")
    print("✓ Gradient Accumulation: 2 steps")
    print("✓ DataLoader Prefetching: Enabled")
    
    # Training loop
    print("\n[5/8] Training...")
    best_val_tss = -1.0
    best_model_weights = None
    checkpoint_dir = './checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    NUM_EPOCHS = 5
    ACCUMULATION_STEPS = 2
    
    training_history = {
        'epoch': [], 'train_loss': [], 'val_loss': [],
        'val_tss': [], 'val_pod': [], 'val_far': []
    }
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    training_start = time.time()
    
    for epoch in range(1, NUM_EPOCHS + 1):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_start = time.time()
        
        train_loss = train_epoch_optimized(
            model, train_loader, optimizer, device, scaler, ACCUMULATION_STEPS
        )
        
        val_loss, val_metrics = evaluate_optimized(model, val_loader, device)
        val_tss = val_metrics['TSS']
        
        scheduler.step(val_tss)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_time = time.time() - epoch_start
        
        training_history['epoch'].append(epoch)
        training_history['train_loss'].append(train_loss)
        training_history['val_loss'].append(val_loss)
        training_history['val_tss'].append(val_tss)
        training_history['val_pod'].append(val_metrics['POD'])
        training_history['val_far'].append(val_metrics['FAR'])
        
        print(f"\nEpoch {epoch}/{NUM_EPOCHS} | {epoch_time:.1f}s")
        print(f"  Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  TSS: {val_tss:.4f} | POD: {val_metrics['POD']:.3f} | FAR: {val_metrics['FAR']:.3f}")
        
        if val_tss > best_val_tss:
            best_val_tss = val_tss
            best_model_weights = model.state_dict() if not isinstance(model, nn.DataParallel) else model.module.state_dict()
            
            checkpoint_path = os.path.join(checkpoint_dir, f'best_model_tss{best_val_tss:.3f}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model_weights,
                'val_tss': val_tss,
                'training_history': training_history
            }, checkpoint_path)
            
            print(f"  ✓ Best model saved (TSS={best_val_tss:.4f})")
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_training_time = time.time() - training_start
    
    # Evaluate
    print("\n[6/8] Evaluating on test set...")
    if best_model_weights is not None:
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(best_model_weights)
        else:
            model.load_state_dict(best_model_weights)
    
    model.eval()
    test_loss, test_metrics = evaluate_optimized(model, test_loader, device)
    
    print(f"\nTest Metrics:")
    print(f"  Loss: {test_loss:.4f} | TSS: {test_metrics['TSS']:.4f}")
    print(f"  POD: {test_metrics['POD']:.4f} | FAR: {test_metrics['FAR']:.4f}")
    print(f"  Precision: {test_metrics['Precision']:.4f} | Accuracy: {test_metrics['Accuracy']:.4f}")
    
    # Export
    print("\n[7/8] Exporting to TorchScript...")
    export_dir = './exported_models'
    os.makedirs(export_dir, exist_ok=True)
    
    model_to_export = model.module if isinstance(model, nn.DataParallel) else model
    model_to_export.eval()
    
    try:
        dummy_input = [
            torch.randn(1, 12, 1, 128, 128, device=device),
            torch.randn(1, 12, 1, 128, 128, device=device)
        ]
        scripted_model = torch.jit.trace(model_to_export, dummy_input)
        ts_path = os.path.join(export_dir, 'sep_predictor_gpu_optimized.pt')
        scripted_model.save(ts_path)
        print(f"✓ Model exported: {ts_path}")
    except Exception as e:
        print(f"⚠ Export failed: {e}")
    
    # Save metadata
    metadata = {
        'architecture': 'CNN-LSTM-Transformer-GPU-Optimized',
        'total_training_time': total_training_time,
        'epochs': NUM_EPOCHS,
        'best_val_tss': best_val_tss,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'gpu_optimization': {
            'mixed_precision': True,
            'gradient_accumulation': ACCUMULATION_STEPS,
            'cudnn_benchmark': True,
            'tf32_enabled': True
        },
        'export_date': datetime.now().isoformat(),
        'device': str(device)
    }
    
    metadata_path = os.path.join(export_dir, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✓ Metadata saved")
    
    print("\n" + "="*80)
    print("✓ GPU-OPTIMIZED PIPELINE COMPLETE")
    print("="*80)
    print(f"\n⏱ Total Training Time: {total_training_time:.1f}s ({total_training_time/60:.1f}m)")
    print(f"⚡ Throughput: {len(train_ds)*NUM_EPOCHS/total_training_time:.1f} samples/sec")
    print(f"💾 Checkpoints: {checkpoint_dir}/")
    print(f"📦 Models: {export_dir}/")

if __name__ == "__main__":
    main()
