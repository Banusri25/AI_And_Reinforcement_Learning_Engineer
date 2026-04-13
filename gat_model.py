import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym

class TrafficGAT(nn.Module):
    """
    A PyTorch Geometric Model that applies a Graph Attention Layer over
    the traffic network graph to enable communication between intersections.
    """
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(TrafficGAT, self).__init__()
        
        # 2-Layer Graph Attention Network
        self.conv1 = GATConv(in_channels, hidden_channels, heads=2, concat=True)
        self.conv2 = GATConv(hidden_channels * 2, out_channels, heads=1, concat=False)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index):
        # x is the node feature matrix [Num Nodes, Feature Dim]
        # edge_index is the connectivity matrix [2, Num Edges]
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.conv2(x, edge_index)
        return x

class PyGSB3FeatureExtractor(BaseFeaturesExtractor):
    """
    Custom Feature Extractor for Stable-Baselines3 that wraps the PyG GAT model.
    SB3 passes flat observations, we reconstruct the graph here.
    """
    def __init__(self, observation_space: gym.spaces.Box, 
                 features_dim: int, 
                 num_intersections: int, 
                 obs_per_node: int, 
                 edge_index: torch.Tensor):
        # We must call the parent constructor
        super(PyGSB3FeatureExtractor, self).__init__(observation_space, features_dim)
        
        self.num_intersections = num_intersections
        self.obs_per_node = obs_per_node
        
        # Static graph structure
        # In a real model, this would be computed once based on SUMO net structure
        self.edge_index = edge_index
        
        # Initialize the Graph Network
        self.gat = TrafficGAT(
            in_channels=obs_per_node,
            hidden_channels=32,
            out_channels=16 # 16 features per node after message-passing
        )
        
        # The output of this extractor to the SB3 policy is the flattened node embeddings
        # So features_dim = num_intersections * out_channels

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # SB3 passes a batch of observations: [Batch Size, Num Nodes * Obs per Node]
        batch_size = observations.shape[0]
        
        # We need to reshape this to [Batch Size * Num Nodes, Obs per Node]
        # for standard PyG batch processing, or handle one-by-one.
        # For simplicity in this skeleton, we reshape and assume static edges.
        x = observations.view(-1, self.obs_per_node)
        
        # In a generic batch setup for PyG, we duplicate the edge_index for each item
        # But as a simple static unbatched placeholder:
        # Assuming batch_size=1 (like in standard inference) or simple graph replication
        # You'd normally use PyG's DataLoader to generate batch edge index.
        # This acts on the node features.
        
        node_embeddings = self.gat(x, self.edge_index) # Output shape: [Num Nodes, 16]
        
        # Flatten back for the SB3 MLP policy
        return node_embeddings.view(batch_size, -1)
