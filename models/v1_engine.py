
import torch
import torch.nn as nn
from models.tunneling_lib import UniversalTunnelingNetwork, create_tunneling_model

# This file now acts as a Production Adapter for the Universal Library.
# It ensures backward compatibility while using the powerful extensible core.

def build_v1(legacy_dim=122, modern_dim=78):
    """
    Factory function that initializes the Universal Tunneling Network
    with the standard V1 configuration (Legacy + Modern gates).
    """
    return create_tunneling_model(
        datasets_config={
            'legacy': legacy_dim,
            'modern': modern_dim
        },
        latent_dim=128
    )

# Alias for type-checking if needed elsewhere
TunnelingLearningEngine = UniversalTunnelingNetwork
