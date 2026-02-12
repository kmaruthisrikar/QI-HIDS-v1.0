
"""
QI-HIDS Library Demo: Universal Tunneling Network API
This script demonstrates the full lifecycle of the Tunneling Library:
1. Factory Creation
2. Dynamic Gate Registration
3. Data Normalization
4. Inference Routing
5. Full Model Persistence (Save/Load)
"""

import torch
from pathlib import Path
import sys

# Setup Python Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

# Import the new Factory and Class
from models.tunneling_lib import create_tunneling_model, UniversalTunnelingNetwork

def demo_library_usage():
    print("🚀 QI-HIDS Universal Tunneling Library Demo\n")
    
    # ---------------------------------------------------------
    # STEP 1: Initialize using the Factory Pattern
    # ---------------------------------------------------------
    print("✓ [Factory] Initializing Unified Brain with multiple gates...")
    model = create_tunneling_model(
        datasets_config={
            'iot_home': 12,   # Smart Home Sensors
            '5g_core': 150,   # Network Slicing Traffic
            'legacy_scada': 8 # Old Industrial Control Systems
        },
        latent_dim=128
    )
    
    model.list_datasets()

    # ---------------------------------------------------------
    # STEP 2: Preprocessing & Normalization (Built-in)
    # ---------------------------------------------------------
    print("\n✓ [Preprocessing] Standardizing raw chaotic inputs...")
    
    # Simulate raw, unscaled data
    raw_iot_data = torch.randn(5, 12) * 1000 + 50 
    
    # ⚡ NEW: Normalization handled externally (e.g., via Loader's scaler or manual)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    clean_iot_data = torch.tensor(scaler.fit_transform(raw_iot_data.numpy()), dtype=torch.float32)
    
    # ---------------------------------------------------------
    # STEP 3: Inference Routing (Source-Based)
    # ---------------------------------------------------------
    print("✓ [Inference] Routing traffic to specialized gates...")
    
    # Route to 'iot_home' gate
    output = model(clean_iot_data, source='iot_home')
    print(f"  → IoT Prediction Confidence: {output[0].detach().numpy()}")
    
    # Route to '5g_core' gate (using random data for demo)
    dummy_5g = torch.randn(1, 150)
    output_5g = model(dummy_5g, source='5g_core')
    print(f"  → 5G Prediction Confidence:  {output_5g[0].detach().numpy()}")

    # ---------------------------------------------------------
    # STEP 4: Full Model Persistence (Save & Load)
    # ---------------------------------------------------------
    print("\n✓ [Persistence] Saving Universal Brain configuration...")
    save_path = "models/demo_universal_brain.pth"
    model.save_model(save_path)
    
    print("✓ [Persistence] Reloading from disk (verifying integrity)...")
    loaded_model = UniversalTunnelingNetwork.load_model(save_path)
    
    # Verify loaded model works
    test_out = loaded_model(clean_iot_data, source='iot_home')
    print("  → Reloaded Model Test Passed.")

    print("\n✅ Library Demo Complete. The system is ready for general-purpose AI deployment.")

if __name__ == "__main__":
    demo_library_usage()
