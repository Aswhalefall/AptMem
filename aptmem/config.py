from dataclasses import dataclass


@dataclass
class OldestConfig:
    latent_tree_descriptor_dim: int = 96
    latent_tree_projection_seed: int = 1337
    latent_tree_k_weight: float = 0.70
    latent_tree_min_similarity: float = 0.82
    latent_tree_min_k_similarity: float = 0.78
    latent_tree_min_v_similarity: float = 0.30
    latent_tree_min_margin: float = 0.01
    latent_tree_max_dispersion: float = 0.18
    latent_tree_search_query_block: int = 512
    latent_tree_search_node_block: int = 4096
    latent_tree_update_batch: int = 512
    latent_tree_search_backend: str = "exact"
    latent_tree_coarse_dim: int = 24
    latent_tree_coarse_candidates: int = 128
    latent_tree_update_backend: str = "streaming"
    latent_tree_fill_backend: str = "uniform"
    latent_tree_max_merges_per_node_per_batch: int = 4
    latent_tree_representatives: int = 1
    latent_tree_representative_strategy: str = "oldest"
    latent_tree_history_budget_ratio: float = 0.25
    latent_tree_max_history_tokens: int = 0
    latent_tree_recent_frames: int = 3
    latent_tree_full_history_warmup_frames: int = 12
    latent_tree_budget_ramp_frames: int = 60
    latent_tree_fill_budget: bool = True
    # Soft-budget union: retain first latent-frame node representatives.
    latent_tree_pin_first_frame: bool = True
    latent_tree_count_weight_power: float = 0.0
    latent_tree_recency_weight: float = 0.15
    latent_tree_dispersion_weight: float = 1.0
