from zatom.models.architectures.transformer.property_embedders import ScalarPropertyEmbedder


class BandGapEmbedder(ScalarPropertyEmbedder):
    """Embeds a scalar band gap (eV) into the model's conditioning space.

    Kept for the `lora_bandgap` / `fullft_bandgap` configs and their checkpoints: a
    `ScalarPropertyEmbedder` with no standardisation, so its parameter names (`mlp.*`) and its
    outputs are unchanged. NaN = unknown band gap = null condition (zero embedding).

    Args:
        hidden_size: Output embedding dimension (= model hidden_size).
        dropout_prob: Probability of zeroing the embedding during training (CFG null token).
    """

    def __init__(self, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__(hidden_size, dropout_prob=dropout_prob, shift=0.0, scale=1.0)
