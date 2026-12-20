import torch
import torch.nn as nn
import torch.nn.functional as F

class QuantumTunnel(nn.Module):
    """
    Quantum-Inspired Stabilization Layer
    Dampens extreme values using learnable strictly-positive per-channel barriers.
    Formula: f(x, b) = b * tanh(x / (b + eps)), with b = clamp(barrier, min=1e-4) > 0.
    """
    def __init__(self, channels, tunnel_width=0.15, min_barrier=1e-4):
        super().__init__()
        self.min_barrier = float(min_barrier)
        self.barrier = nn.Parameter(torch.ones(channels) * tunnel_width)

    def effective_barrier(self):
        return torch.clamp(self.barrier, min=self.min_barrier)

    def forward(self, x):
        b = self.effective_barrier()
        return torch.tanh(x / (b + 1e-6)) * b


class MultiPathFeatureBreaker(nn.Module):
    """
    Self-gated multi-path stabilization in input space.
    Initializes parallel QuantumTunnel paths with distinct barrier widths
    so paths break symmetry and can specialize during training.
    """
    def __init__(self, channels, num_paths=2):
        super().__init__()
        if num_paths == 1:
            widths = [0.15]
        else:
            widths = torch.linspace(0.05, 0.35, steps=num_paths).tolist()
        self.paths = nn.ModuleList([QuantumTunnel(channels, tunnel_width=w) for w in widths])
        self.gate = nn.Linear(channels, 1)  # Neural gate to blend tunneled vs raw path

    def forward(self, x):
        g = torch.sigmoid(self.gate(x))
        tunneled = torch.stack([p(x) for p in self.paths], dim=0).mean(dim=0)
        return (g * tunneled) + ((1.0 - g) * x)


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
    
    def __init__(
        self,
        latent_dim=128,
        use_tunnel=True,
        use_residual=True,
        dropout_p=0.1,
        use_clarity=False,
        clarity_threshold=0.85,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_tunnel = use_tunnel
        self.use_residual = use_residual
        self.dropout_p = float(dropout_p)
        self.use_clarity = use_clarity
        self.clarity_threshold = float(clarity_threshold)
        self.projections = nn.ModuleDict()  # Dynamic projection gates
        self.input_tunnels = nn.ModuleDict() # Input-native tunneling logic
        
        # Shared Holographic Manifold (dimension-agnostic core)
        self.manifold = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),  # Holographic redundancy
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
    
    def add_dataset(self, name, input_dim, use_input_tunnel=False, num_tunnels=2):
        """
        Add a new projection gate for a new dataset.
        
        Args:
            name (str): Dataset identifier (e.g., 'kdd', 'cicids', 'unsw')
            input_dim (int): Number of features in the dataset
            use_input_tunnel (bool): If True, applies an initial Quantum Tunnel to break 
                                     imbalanced feature overlapping in native space.
            num_tunnels (int): Number of parallel quantum tunnels to use if use_input_tunnel is True.
        
        Example:
            model.add_dataset('unsw', 69, use_input_tunnel=True, num_tunnels=8)
        """
        # Validation
        if not isinstance(name, str):
            raise TypeError(f"Dataset name must be string, got {type(name)}")
        
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be positive integer, got {input_dim}")
        
        # YOUR LOGIC: Dynamic Space Division.
        # Initialize if it doesn't exist, OR if a different number of tunnels is requested.
        current_tunnels = len(self.input_tunnels[name].paths) if name in self.input_tunnels else 0
        if use_input_tunnel and (name not in self.input_tunnels or current_tunnels != num_tunnels):
            self.input_tunnels[name] = MultiPathFeatureBreaker(input_dim, num_paths=num_tunnels)
            print(f"  + Added Multi-Path Feature Breaker for '{name}' (Divided Space, {num_tunnels} paths)")
        
        if name not in self.projections:
            # Create projection gate only if new
            self.projections[name] = nn.Sequential(
                nn.Linear(input_dim, self.latent_dim),
                nn.LayerNorm(self.latent_dim),
                nn.GELU()
            )
            print(f"✓ Created NEW projection gate: '{name}' ({input_dim}D -> {self.latent_dim}D)")
        else:
            print(f"✓ Preserved EXISTING projection gate for '{name}'")
    
    def forward(self, x, source=None, era=None, return_logits=False):
        """
        Forward pass through the network.

        Args:
            x (tensor): Input features [batch_size, input_dim]
            source (str): Dataset name
            era (str): Legacy parameter name
            return_logits (bool): If True, return raw unnormalized logits even in eval mode.

        Returns:
            tensor: Raw logits [B, 2] during training or when return_logits=True;
                    softmax probabilities [B, 2] during eval otherwise.
        """
        target_source = source if source is not None else era
        if target_source is None:
            raise ValueError("Must provide 'source' parameter")

        if target_source not in self.projections:
            available = list(self.projections.keys())
            raise ValueError(
                f"Unknown source: '{target_source}'\n"
                f"Available sources: {available}\n"
                f"Use model.add_dataset('{target_source}', input_dim) first."
            )

        # 0. Optional input-space stabilization
        if target_source in self.input_tunnels:
            x = self.input_tunnels[target_source](x)

        # 1. Project to unified manifold
        x = self.projections[target_source](x)

        # 2. Holographic manifold with optional residual skip-connection
        latent_res = self.manifold(x)
        latent = (x + latent_res) if self.use_residual else latent_res

        # 3. Optional quantum stabilization
        stabilized = self.tunnel(latent) if self.use_tunnel else latent

        # 4. Decision head
        logits = self.head(stabilized)

        if self.training or return_logits:
            return logits

        # 5. Softmax probabilities (+ optional inference-time Clarity Amplification)
        probs = torch.softmax(logits, dim=1)

        if getattr(self, 'use_clarity', False):
            thr = getattr(self, 'clarity_threshold', 0.85)
            conf_mask = probs.max(dim=1).values > thr
            if conf_mask.any():
                expanded_mask = conf_mask.unsqueeze(1).expand_as(probs)
                indices = probs.argmax(dim=1)
                one_hot = torch.zeros_like(probs)
                one_hot.scatter_(1, indices.unsqueeze(1), 1.0)
                probs = torch.where(expanded_mask, one_hot, probs)

        return probs
    
    def get_manifold_state(self, x, source, stabilized=True):
        """
        Returns the latent vector [batch_size, latent_dim].
        """
        if source not in self.projections:
            raise ValueError(f"Unknown source: '{source}'")
        
        with torch.no_grad():
            if source in self.input_tunnels:
                x = self.input_tunnels[source](x)
            x = self.projections[source](x)
            latent_res = self.manifold(x)
            latent = (x + latent_res) if self.use_residual else latent_res
            
            if stabilized and self.use_tunnel:
                return self.tunnel(latent)
            
            return latent
    
    def save_model(self, path, extra=None):
        """
        Save model with dataset configuration and optional metadata (e.g., scalers).
        """
        checkpoint = {
            'state_dict': self.state_dict(),
            'latent_dim': self.latent_dim,
            'use_tunnel': self.use_tunnel,
            'use_residual': self.use_residual,
            'dropout_p': self.dropout_p,
            'datasets': {
                name: {
                    'input_dim': list(proj.children())[0].in_features,
                    'use_input_tunnel': name in self.input_tunnels,
                    'num_tunnels': len(self.input_tunnels[name].paths) if name in self.input_tunnels else 0
                }
                for name, proj in self.projections.items()
            }
        }
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, path)
        print(f"✓ Model saved to: {path}")
        print(f"  Datasets: {list(checkpoint['datasets'].keys())}")
    
    @classmethod
    def load_model(cls, path, device='cpu', return_checkpoint=False):
        """
        Load model with dataset configuration.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        
        model = cls(
            latent_dim=checkpoint['latent_dim'],
            use_tunnel=checkpoint.get('use_tunnel', True),
            use_residual=checkpoint.get('use_residual', True),
            dropout_p=checkpoint.get('dropout_p', 0.1),
        )
        
        for name, config in checkpoint['datasets'].items():
            if isinstance(config, dict):
                model.add_dataset(
                    name, 
                    config['input_dim'], 
                    use_input_tunnel=config.get('use_input_tunnel', False),
                    num_tunnels=config.get('num_tunnels', 2)
                )
            else:
                model.add_dataset(name, config)
        
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        model.eval()
        model = model.to(device)
        
        print(f"✓ Model loaded from: {path}")
        print(f"  Datasets: {list(checkpoint['datasets'].keys())}")
        
        if return_checkpoint:
            return model, checkpoint
        return model
    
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
