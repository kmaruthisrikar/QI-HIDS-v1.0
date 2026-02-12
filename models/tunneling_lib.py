import torch
import torch.nn as nn
import torch.nn.functional as F

class QuantumTunnel(nn.Module):
    """
    Quantum-Inspired Stabilization Layer
    Dampens extreme values using learnable per-channel barriers.
    Formula: f(x,b) = b * tanh(x/b)
    """
    def __init__(self, channels, tunnel_width=0.15):
        super().__init__()
        self.barrier = nn.Parameter(torch.ones(channels) * tunnel_width)

    def forward(self, x):
        return torch.tanh(x / (self.barrier + 1e-6)) * self.barrier


class UniversalTunnelingNetwork(nn.Module):
    """
    Universal Tunneling Learning Architecture
    
    Dimension-agnostic neural network that learns from datasets with
    arbitrary input dimensionalities by projecting them through specialized
    asymmetric gates into a unified behavioral manifold.
    
    Usage:
        model = UniversalTunnelingNetwork()
        model.add_dataset('kdd', 36)
        model.add_dataset('cicids', 78)
        model.add_dataset('unsw', 49)
        
        # Training
        output = model(features, source='kdd')
        loss = criterion(output, labels)
        
        # Inference
        model.eval()
        prediction = model(features, source='cicids')
    """
    
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.projections = nn.ModuleDict()  # Dynamic projection gates
        
        # Shared Holographic Manifold (dimension-agnostic core)
        self.manifold = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(0.1),  # Holographic redundancy
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU()
        )
        
        # Quantum Tunneling Stabilization Layer
        self.tunnel = QuantumTunnel(latent_dim, tunnel_width=0.15)
        
        # Decision Head
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2)  # Binary: [Normal, Malicious]
        )
    
    def add_dataset(self, name, input_dim):
        """
        Add a new projection gate for a new dataset.
        
        Args:
            name (str): Dataset identifier (e.g., 'kdd', 'cicids', 'unsw')
            input_dim (int): Number of features in the dataset
        
        Example:
            model.add_dataset('my_dataset', 50)
        """
        # Validation
        if not isinstance(name, str):
            raise TypeError(f"Dataset name must be string, got {type(name)}")
        
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be positive integer, got {input_dim}")
        
        if name in self.projections:
            print(f"⚠️  Warning: Dataset '{name}' already exists. Overwriting.")
        
        # Create projection gate
        self.projections[name] = nn.Sequential(
            nn.Linear(input_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.GELU()
        )
        
        print(f"✓ Added projection gate: '{name}' ({input_dim}D -> {self.latent_dim}D)")
    
    def forward(self, x, source=None, era=None):
        """
        Forward pass through the network.
        
        Args:
            x (tensor): Input features [batch_size, input_dim]
            source (str): Dataset name (preferred parameter name)
            era (str): Legacy parameter name (for backward compatibility)
        
        Returns:
            probs (tensor): Probability distribution [batch_size, 2]
        """
        # Support legacy 'era' parameter
        target_source = source if source is not None else era
        
        # Validation
        if target_source is None:
            raise ValueError("Must provide 'source' parameter")
        
        if target_source not in self.projections:
            available = list(self.projections.keys())
            raise ValueError(
                f"Unknown source: '{target_source}'\n"
                f"Available sources: {available}\n"
                f"Use model.add_dataset('{target_source}', input_dim) first."
            )
        
        # 1. Project to unified manifold
        x = self.projections[target_source](x)
        
        # 2. Holographic manifold with residual connection
        latent_res = self.manifold(x)
        latent = x + latent_res  # Holographic skip-connection
        
        # 3. Quantum stabilization
        stabilized = self.tunnel(latent)
        
        # 4. Decision
        logits = self.head(stabilized)
        
        if self.training:
             return logits

        # 5. Holographic Clarity (optional, for categorical hard-decisions)
        probs = torch.softmax(logits, dim=1)
        
        # Only apply confidence boosting if explicitly requested (not recommended for safety-eval)
        if hasattr(self, 'use_clarity') and self.use_clarity:
            conf_mask = probs.max(dim=1).values > 0.85
            if conf_mask.any():
                expanded_mask = conf_mask.unsqueeze(1).expand_as(probs)
                indices = probs.argmax(dim=1)
                one_hot = torch.zeros_like(probs)
                one_hot.scatter_(1, indices.unsqueeze(1), 1.0)
                probs = torch.where(expanded_mask, one_hot, probs)
        
        return probs
    
    def get_manifold_state(self, x, source, stabilized=True):
        """
        Returns the 128D latent vector.
        
        Args:
            x (tensor): Input features
            source (str): Dataset name
            stabilized (bool): If True, applies the Quantum Tunneling barrier.
                              If False, returns raw holographic manifold (better for anomaly detection).
        
        Returns:
            latent (tensor): 128D latent representation
        """
        if source not in self.projections:
            raise ValueError(f"Unknown source: '{source}'")
        
        with torch.no_grad():
            x = self.projections[source](x)
            latent_res = self.manifold(x)
            latent = x + latent_res
            
            if stabilized:
                return self.tunnel(latent)
            
            return latent
    
    def save_model(self, path):
        """
        Save model with dataset configuration.
        
        Args:
            path (str): Path to save file (.pth)
        """
        checkpoint = {
            'state_dict': self.state_dict(),
            'latent_dim': self.latent_dim,
            'datasets': {
                name: list(proj.children())[0].in_features 
                for name, proj in self.projections.items()
            }
        }
        torch.save(checkpoint, path)
        print(f"✓ Model saved to: {path}")
        print(f"  Datasets: {list(checkpoint['datasets'].keys())}")
    
    @classmethod
    def load_model(cls, path, device='cpu'):
        """
        Load model with dataset configuration.
        
        Args:
            path (str): Path to saved file (.pth)
            device (str): Device to load model onto
        
        Returns:
            model (UniversalTunnelingNetwork): Loaded model
        """
        checkpoint = torch.load(path, map_location=device)
        
        # Create model
        model = cls(latent_dim=checkpoint['latent_dim'])
        
        # Recreate all projection gates
        for name, input_dim in checkpoint['datasets'].items():
            model.add_dataset(name, input_dim)
        
        # Load weights
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        
        print(f"✓ Model loaded from: {path}")
        print(f"  Datasets: {list(checkpoint['datasets'].keys())}")
        
        return model.to(device)
    
    def list_datasets(self):
        """Print all registered datasets and their dimensions."""
        if not self.projections:
            print("No datasets registered yet.")
            return
        
        print(f"\nRegistered Datasets ({len(self.projections)}):")
        print("-" * 40)
        for name, proj in self.projections.items():
            input_dim = list(proj.children())[0].in_features
            print(f"  • {name}: {input_dim}D -> {self.latent_dim}D")
        print("-" * 40)


# Factory function for easy creation
def create_tunneling_model(datasets_config=None, latent_dim=128):
    """
    Create and configure a Tunneling Learning model.
    
    Args:
        datasets_config (dict): {name: input_dim} mapping
        latent_dim (int): Latent manifold dimensionality
    
    Returns:
        model (UniversalTunnelingNetwork)
    
    Example:
        model = create_tunneling_model({
            'kdd': 36,
            'cicids': 78,
            'unsw': 49
        })
    """
    model = UniversalTunnelingNetwork(latent_dim=latent_dim)
    
    if datasets_config:
        for name, input_dim in datasets_config.items():
            model.add_dataset(name, input_dim)
    
    return model
