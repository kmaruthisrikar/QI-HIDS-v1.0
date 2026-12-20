
import torch
import torch.nn as nn
from models.tunneling_lib import UniversalTunnelingNetwork, create_tunneling_model

# This file now acts as a Production Adapter for the Universal Library.
# It ensures backward compatibility while using the powerful extensible core.

def build_v1(legacy_dim=38, modern_dim=78, use_tunnel=True, use_residual=True, dropout_p=0.1, use_clarity=False):
    """
    Factory function that initializes the Universal Tunneling Network
    with the standard V1 configuration (Legacy + Modern gates).
    """
    model = UniversalTunnelingNetwork(
        latent_dim=128,
        use_tunnel=use_tunnel,
        use_residual=use_residual,
        dropout_p=dropout_p,
        use_clarity=use_clarity,
    )
    model.add_dataset('legacy', legacy_dim)
    model.add_dataset('modern', modern_dim)
    return model

# Alias for type-checking if needed elsewhere
TunnelingLearningEngine = UniversalTunnelingNetwork
