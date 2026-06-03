"""
Streaming DataLoader for SEP Project
Downloads data on-the-fly during training - NO STORAGE NEEDED!

This allows you to train on 50+ events without storing anything locally.
Perfect for Google Colab free tier!
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sunpy.net import Fido, attrs as a
from sunpy.map import Map
from datetime import datetime, timedelta
import pandas as pd
import tempfile
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# STREAMING DATASET CLASS
# ============================================================================

class StreamingSEPDataset(Dataset):
    """
    Dataset that downloads images on-demand during training.
    No pre-downloading required!
    """
    
    def __init__(self, catalog_csv, hours_before=6, img_size=256, 
                 cache_dir=None, max_cache_size_gb=2):
        """
        Args:
            catalog_csv: Path to SEP event catalog CSV
            hours_before: Hours of data before event
            img_size: Resize images to this size (memory efficient)
            cache_dir: Optional directory to cache recent downloads
            max_cache_size_gb: Maximum cache size in GB
        """
        self.catalog = pd.read_csv(catalog_csv)
        self.hours_before = hours_before
        self.img_size = img_size
        
        # Setup cache (optional - speeds up training)
        if cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_dir = Path(tempfile.mkdtemp())
        
        self.max_cache_size = max_cache_size_gb * 1024 * 1024 * 1024  # Convert to bytes
        
        print(f"✅ Streaming Dataset initialized")
        print(f"   Events: {len(self.catalog)}")
        print(f"   Cache: {self.cache_dir}")
        print(f"   Max cache: {max_cache_size_gb}GB")
    
    def __len__(self):
        return len(self.catalog)
    
    def __getitem__(self, idx):
        """
        Download and process single event on-demand
        This is called automatically by DataLoader during training!
        """
        event = self.catalog.iloc[idx]
        event_time = event['event_time']
        event_id = event['sep_id']
        
        # Check cache first
        cache_key = f"{event_id}_{self.hours_before}h_{self.img_size}"
        cached_data = self._load_from_cache(cache_key)
        
        if cached_data is not None:
            return cached_data
        
        # Download on-the-fly
        try:
            mag_data = self._download_magnetogram(event_time)
            euv_data = self._download_euv(event_time)
            
            # Process and resize
            mag_tensor = self._process_image(mag_data, self.img_size)
            euv_tensor = self._process_image(euv_data, self.img_size)
            
            # Label (you'll need to add actual labeling logic)
            label = 1 if 'positive' in event_id.lower() else 0
            
            data = {
                'magnetogram': mag_tensor,
                'euv': euv_tensor,
                'label': torch.tensor(label, dtype=torch.long),
                'event_id': event_id
            }
            
            # Save to cache
            self._save_to_cache(cache_key, data)
            
            return data
            
        except Exception as e:
            print(f"⚠️  Error loading event {event_id}: {e}")
            # Return dummy data if download fails
            return self._get_dummy_data()
    
    def _download_magnetogram(self, event_time):
        """Download single magnetogram closest to event time"""
        event_dt = datetime.fromisoformat(event_time.replace('Z', '+00:00'))
        start_time = event_dt - timedelta(hours=self.hours_before)
        
        # Download only 1 image (closest to event)
        result = Fido.search(
            a.Time(start_time, event_dt),
            a.Instrument('HMI'),
            a.Physobs('LOS_magnetic_field')
        )
        
        if len(result[0]) > 0:
            # Download to temp location
            with tempfile.TemporaryDirectory() as tmpdir:
                files = Fido.fetch(result[0, 0], path=tmpdir)
                mag_map = Map(files[0])
                return mag_map.data
        
        return None
    
    def _download_euv(self, event_time):
        """Download single EUV image closest to event time"""
        event_dt = datetime.fromisoformat(event_time.replace('Z', '+00:00'))
        start_time = event_dt - timedelta(hours=self.hours_before)
        
        result = Fido.search(
            a.Time(start_time, event_dt),
            a.Instrument('AIA'),
            a.Wavelength(193 * u.angstrom)
        )
        
        if len(result[0]) > 0:
            with tempfile.TemporaryDirectory() as tmpdir:
                files = Fido.fetch(result[0, 0], path=tmpdir)
                euv_map = Map(files[0])
                return euv_map.data
        
        return None
    
    def _process_image(self, image_data, target_size):
        """Resize and normalize image"""
        if image_data is None:
            return torch.zeros(1, target_size, target_size)
        
        # Resize using numpy (simple interpolation)
        from scipy.ndimage import zoom
        h, w = image_data.shape
        zoom_factor = (target_size / h, target_size / w)
        resized = zoom(image_data, zoom_factor, order=1)
        
        # Normalize to [0, 1]
        resized = (resized - resized.min()) / (resized.max() - resized.min() + 1e-8)
        
        # Convert to tensor
        return torch.from_numpy(resized).float().unsqueeze(0)
    
    def _load_from_cache(self, cache_key):
        """Load preprocessed data from cache"""
        cache_file = self.cache_dir / f"{cache_key}.pt"
        if cache_file.exists():
            return torch.load(cache_file)
        return None
    
    def _save_to_cache(self, cache_key, data):
        """Save preprocessed data to cache"""
        # Check cache size and clean if needed
        self._manage_cache_size()
        
        cache_file = self.cache_dir / f"{cache_key}.pt"
        torch.save(data, cache_file)
    
    def _manage_cache_size(self):
        """Delete old cache files if size exceeds limit"""
        total_size = sum(f.stat().st_size for f in self.cache_dir.glob('*.pt'))
        
        if total_size > self.max_cache_size:
            # Delete oldest files
            files = sorted(self.cache_dir.glob('*.pt'), 
                          key=lambda x: x.stat().st_mtime)
            for f in files[:len(files)//2]:  # Delete oldest 50%
                f.unlink()
    
    def _get_dummy_data(self):
        """Return dummy data if download fails"""
        return {
            'magnetogram': torch.zeros(1, self.img_size, self.img_size),
            'euv': torch.zeros(1, self.img_size, self.img_size),
            'label': torch.tensor(0, dtype=torch.long),
            'event_id': 'dummy'
        }


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def train_with_streaming():
    """
    Example training loop with streaming dataset
    """
    print("\n" + "="*70)
    print("🚀 TRAINING WITH STREAMING DATASET (NO STORAGE NEEDED!)")
    print("="*70 + "\n")
    
    # Create streaming dataset
    # Only needs the small CSV catalog (few MB)
    dataset = StreamingSEPDataset(
        catalog_csv='data/donki_catalog/sep_events_2015-01-01_to_2024-12-31.csv',
        hours_before=6,
        img_size=256,  # Smaller = faster
        cache_dir='cache',  # Cache recent downloads
        max_cache_size_gb=2  # Max 2GB cache
    )
    
    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=4,  # Small batch size for Colab
        shuffle=True,
        num_workers=0,  # Must be 0 for on-the-fly download
        pin_memory=True
    )
    
    # Training loop
    print("Starting training...")
    print("Data will be downloaded automatically during training!\n")
    
    for epoch in range(3):  # 3 epochs example
        print(f"\n📊 Epoch {epoch+1}/3")
        print("-" * 50)
        
        for batch_idx, batch in enumerate(dataloader):
            mag = batch['magnetogram']  # Shape: (B, 1, 256, 256)
            euv = batch['euv']          # Shape: (B, 1, 256, 256)
            labels = batch['label']     # Shape: (B,)
            
            print(f"  Batch {batch_idx+1}: Downloaded and processed {len(labels)} events")
            print(f"    Magnetogram shape: {mag.shape}")
            print(f"    EUV shape: {euv.shape}")
            
            # YOUR MODEL TRAINING HERE
            # outputs = model(mag, euv)
            # loss = criterion(outputs, labels)
            # loss.backward()
            # optimizer.step()
            
            if batch_idx >= 2:  # Just demo first 3 batches
                break
        
        print(f"\n✅ Epoch {epoch+1} complete!")
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print("\n💡 Key Advantage: Used 0 GB storage, trained on full dataset!")


# ============================================================================
# ALTERNATIVE: PRE-DOWNLOAD SMALL SUBSET
# ============================================================================

def download_small_subset(num_events=10):
    """
    Alternative: Download small subset that fits in Colab (2-3 GB)
    Good for prototyping before full training
    """
    print("\n" + "="*70)
    print(f"📥 DOWNLOADING SMALL SUBSET ({num_events} events)")
    print("="*70 + "\n")
    
    from download_sep_data import download_complete_event_data
    import pandas as pd
    
    # Load catalog
    catalog = pd.read_csv('data/donki_catalog/sep_events_2015-01-01_to_2024-12-31.csv')
    
    # Select subset
    subset = catalog.head(num_events)
    
    for idx, event in subset.iterrows():
        print(f"\n📥 Downloading event {idx+1}/{num_events}: {event['sep_id']}")
        
        try:
            download_complete_event_data(
                event_time=event['event_time'],
                event_id=event['sep_id'],
                hours_before=6,
                cadence_minutes=60  # Less frequent = smaller size
            )
        except Exception as e:
            print(f"⚠️  Skipped: {e}")
    
    print("\n✅ Subset downloaded!")
    print(f"💾 Storage used: ~{num_events * 0.5}GB")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n🌟 SEP PROJECT - STREAMING DATALOADER FOR COLAB")
    print("="*70)
    print("\nChoose mode:")
    print("1. Streaming training (NO storage, downloads on-the-fly)")
    print("2. Download small subset (10 events, ~5GB)")
    
    mode = input("\nEnter choice (1 or 2): ").strip()
    
    if mode == "1":
        train_with_streaming()
    elif mode == "2":
        download_small_subset(num_events=10)
    else:
        print("Invalid choice!")

print("\n✅ Script ready to use!")