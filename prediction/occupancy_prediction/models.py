import torch
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F


class MaskedSequenceTransformer(nn.Module):
    """
    A transformer-based model for spatiotemporal prediction of agent features in traffic scenarios
    using attention mechanisms that can optionally be restricted to certain agents or time steps.

    The model processes masked sequences of traffic data. It supports optional positional and agent
    embeddings and produces occupancy predictions across a 5s prediction horizon.

    Args:
        sequence_len (int): Number of historical time steps in each input sample.
        max_agents (int): Maximum number of agents per time step in the input.
        embed_dim (int): Dimension of the embedding vector.
        num_heads (int): Number of attention heads used in the transformer encoder. Enables multi-head attention.
        dropout (float): Dropout probability applied within the transformer layers for regularization. Prevents overfitting.
        num_layers (int): Number of stacked transformer encoder layers.
        use_pos_embed (bool): Whether to use learnable positional embeddings for each time step. Defaults to True.
        use_agent_embed (bool): Whether to use learnable agent embeddings for each agent ID. Defaults to False.
    """

    def __init__(self, sequence_len: int, max_agents: int,
                 embed_dim: int = 64, num_heads: int = 8, dropout: float = 0.1, shared_layers: int = 2,
                 horizon_layers: int = 1,
                 use_pos_embed: bool = True, use_agent_embed: bool = False) -> None:

        super(MaskedSequenceTransformer, self).__init__()

        self.sequence_len = sequence_len
        self.max_agents = max_agents
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_pos_embed = use_pos_embed
        self.use_agent_embed = use_agent_embed
        self.horizon = 5

        # Input embedding
        # Linear embedding layer to project raw input to embed_dim
        self.raw_traffic_embedder = nn.Linear(8, self.embed_dim)

        # Positional and agent embeddings
        self.pos_embedding = nn.Embedding(self.sequence_len, self.embed_dim)
        self.agent_embedding = nn.Embedding(self.max_agents, self.embed_dim)

        # Shared low-level encoder
        shared_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.shared_encoder = nn.TransformerEncoder(
            shared_layer,
            num_layers=shared_layers,
        )

        # Horizon-specific high-level encoders
        self.horizon_encoders = nn.ModuleList([
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dropout=dropout,
                    batch_first=False,
                ),
                num_layers=horizon_layers,
            )
            for _ in range(self.horizon)
        ])

        # Horizon-specific attention pooling
        self.attention_pool_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 1),
            )
            for _ in range(self.horizon)
        ])

        self.post_pool_norm = nn.LayerNorm(embed_dim)

        # Horizon-specific prediction heads
        self.prediction_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 1),
            )
            for _ in range(self.horizon)
        ])


    def forward(self, input_sequence: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the MaskedSequenceTransformer.

        Processes a batch of masked agent trajectories across multiple time steps, applying
        embeddings, transformer encoding and horizon-specific processing to predict zone occupancy across the 5s predicition horizon.

        Args:
            input_sequence (torch.Tensor): A 4D tensor of shape (batch_size, sequence_len, max_agents, num_features). The tensor represents agent data over time.

        Returns:
            torch.Tensor: A tensor of shape (batch_size, 5) representing the predicted occupancy across 5s.
        """

        batch_size, sequence_len, max_agents, num_features = input_sequence.shape
        assert sequence_len == self.sequence_len
        assert max_agents == self.max_agents
        assert num_features == 8

        #Create a mask for zero inputs to avoid attending to zero inputs
        zero_mask = (input_sequence.sum(dim=-1) == 0)  # Shape: (batch_size, sequence_len, max_agents)
        valid_mask = (~zero_mask[:, -1, :]).to(torch.bool)  # (batch, agents)

        # Padding mask used for src_key_padding_mask in transformer
        padding_mask = zero_mask.view(batch_size, -1)  # Shape: (batch_size, sequence_len * max_agents)

        # Embed raw input features
        input_sequence = self.raw_traffic_embedder(input_sequence)  # Shape: (batch_size, sequence_len, max_agents, embed_dim)
        input_sequence = nn.functional.gelu(input_sequence)  # Nonlinearity
        input_sequence = nn.functional.dropout(input_sequence, p=self.dropout, training=self.training)

        # Flatten the sequence for the transformer: combine time and agent dimensions
        flattened_sequence = rearrange(input_sequence, 'b s v e -> b (s v) e')  # Shape: (batch_size, sequence_len * max_agents, embed_dim)

        # Create time step indices for each position in the flattened sequence
        time_step_indices = torch.arange(self.sequence_len).unsqueeze(1).repeat(1, self.max_agents).view(-1).to(input_sequence.device)
        time_step_indices = time_step_indices.unsqueeze(0).repeat(batch_size, 1)  # Shape: (batch_size, sequence_len * max_agents)

        # Create agent indices for each position in the flattened sequence
        agent_indices = torch.arange(self.max_agents).unsqueeze(0).repeat(self.sequence_len, 1).view(-1).to(input_sequence.device)
        agent_indices = agent_indices.unsqueeze(0).repeat(batch_size, 1)  # Shape: (batch_size, sequence_len * max_agents)

        # Add positional and agent embeddings (if enabled)
        if self.use_pos_embed:
            pos_embed = self.pos_embedding(time_step_indices)  # Shape: (batch_size, sequence_len * max_agents, embed_dim)
        else:
            pos_embed = torch.zeros(batch_size, sequence_len * max_agents, self.embed_dim).to(input_sequence.device)

        if self.use_agent_embed:
            agent_embed = self.agent_embedding(agent_indices)  # Shape: (batch_size, sequence_len * max_agents, embed_dim)
        else:
            agent_embed = torch.zeros(batch_size, sequence_len * max_agents, self.embed_dim).to(input_sequence.device)

        # Add positional and agent information to the embeddings
        flattened_sequence = flattened_sequence + pos_embed + agent_embed

        # Transpose for transformer input: (sequence_length * max_agents, batch_size, embed_dim)
        transformer_input = flattened_sequence.transpose(0, 1)

        # Shared Encoder
        # Apply transformer with attention and padding masks
        transformer_output = self.shared_encoder(transformer_input, src_key_padding_mask=padding_mask) # Shape: (sequence_length * max_agents, batch_size, embed_dim)

        logits = []

        # Horizon-specific processing
        for h in range(self.horizon):
            h_out = self.horizon_encoders[h](
                transformer_output,
                src_key_padding_mask=padding_mask,
            ) # Shape: (sequence_length * max_agents, batch_size, embed_dim)

            h_out = h_out.transpose(0, 1) # Shape: (batch_size, sequence_len * max_agents, embed_dim)
            h_out = h_out.view(batch_size, sequence_len, max_agents, self.embed_dim) # Shape: (batch_size, sequence_len, max_agents, embed_dim)

            last_step = h_out[:, -1, :, :]  # # Shape: (batch_size, max_agents, embed_dim)

            # Horizon-specific attention pooling
            scores = self.attention_pool_mlps[h](last_step).squeeze(-1) # Shape: (batch_size, max_agents)
            scores = scores.masked_fill(~valid_mask, float("-1e4"))

            attn = torch.softmax(scores, dim=1) # Shape: (batch_size, max_agents)
            attn = torch.where(
                valid_mask.sum(dim=1, keepdim=True) > 0,
                attn,
                torch.zeros_like(attn),
            )

            pooled = (last_step * attn.unsqueeze(-1)).sum(dim=1) # Shape: (batch_size, max_agents, embed_dim)
            pooled = self.post_pool_norm(pooled)
            pooled = F.dropout(pooled, p=self.dropout, training=self.training) # Shape: (batch_size, embed_dim)

            logits.append(self.prediction_heads[h](pooled)) # Shape: (batch_size, 1)

        return torch.cat(logits, dim=1)  # Shape: (batch_size, 5)


if __name__ == "__main__":
    raise NotImplementedError("This script is not intended to be run directly.")