"""Adapted from https://github.com/carlosinator/tabasco."""

from functools import partial
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from zatom.models.architectures.transformer.common import ChargeSpinEmbedding, SwiGLU
from zatom.models.architectures.transformer.positional_encoder import (
    SinusoidEncoding,
    TimeFourierEncoding,
)
from zatom.models.architectures.transformer.transformer import (
    ModernTransformer,
    ModernTransformerDecoderBlock,
    Transformer,
)
from zatom.utils.pylogger import RankedLogger
from zatom.utils.typing_utils import Bool, Float, Int, typecheck

log = RankedLogger(__name__, rank_zero_only=True)


class TransformerModule(nn.Module):
    """Basic Transformer model for molecule and material representation learning.

    Args:
        spatial_dim: Dimension of spatial coordinates (e.g., 3 for 3D).
        atom_dim: Number of atom types.
        num_heads: Number of attention heads.
        num_layers: Number of transformer layers.
        num_aux_layers: Number of auxiliary transformer layers.
        num_aux_mlip_layers: Number of auxiliary energy and force prediction transformer layers.
        aux_hidden_dim: Dimension of auxiliary transformer layers.
        aux_mlip_hidden_dim: Dimension of auxiliary energy and force prediction transformer layers.
        aux_layer: Layer at which to extract representations for auxiliary tasks.
        hidden_dim: Dimension of the hidden layers.
        num_properties: Number of global properties to predict.
        dataset_embedder: The dataset embedder module.
        spacegroup_embedder: The spacegroup embedder module.
        activation: Activation function to use ("SiLU", "ReLU", "SwiGLU").
        implementation: Implementation type ("transformer", "modern_transformer").
        context_length: Maximum context length for positional encoding.
        rope_base: Base for rotary positional encoding.
        qk_layernorm: Whether to apply layer normalization to query and key in attention.
        use_sdpa: Whether to use scaled dot-product attention.
        jvp_attn: Whether to use JVP attention.
        cross_attention: Whether to use cross-attention layers.
        add_sinusoid_posenc: Whether to add sinusoidal positional encoding.
        concat_combine_input: Whether to concatenate and combine inputs.
        is_conservative: Whether to enforce conservative atomic forces as negative gradients of global energy.
        sum_pool_energy: Whether to sum-pool atom representations for energy prediction.
        separate_energy_force_transformers: Whether to use separate transformers for energy and force predictions.
        mask_material_coords: Whether or not material coordinates are masked in forward().
        custom_weight_init: Custom weight initialization method (None, "xavier", "kaiming", "orthogonal", "uniform", "eye", "normal").
            NOTE: "uniform" does not work well.
        band_gap_embedder: Optional band gap embedder; its output conditions the model.
        band_gap_input: Add the band gap embedding to the input conditioning (as the LoRA run did).
        band_gap_per_block: Also add the band gap embedding before every trunk block, through a
            per-block linear projection initialized to zero, so a pretrained model's outputs are
            unchanged at the start of fine-tuning and each block learns how much to use it.
        band_gap_output: Also add the band gap embedding to the trunk's output, through one more
            zero-initialized projection, so the decoders (which read the trunk output) see the
            condition directly rather than only through what the trunk kept of it.
        property_embedders: Conditioning properties as {name: embedder}, the multi-property form
            of `band_gap_embedder` (give one or the other). Each property is added to the input
            conditioning and, with the flags below, to every block and to the trunk output,
            through its own zero-initialized projections. A null value embeds to zero and so adds
            nothing anywhere: every property is independently optional.
        property_per_block: The multi-property form of `band_gap_per_block`.
        property_output: The multi-property form of `band_gap_output`.
        joint_drop_prob: Training probability of nulling every property and the dataset token
            together (on top of each embedder's own dropout), so the fully unconditional state
            that shared classifier-free guidance queries is well covered.
    """

    @typecheck
    def __init__(
        self,
        spatial_dim: int,
        atom_dim: int,
        num_heads: int,
        num_layers: int,
        num_aux_layers: int,
        num_aux_mlip_layers: int,
        aux_hidden_dim: int,
        aux_mlip_hidden_dim: int,
        aux_layer: int,
        hidden_dim: int,
        num_properties: int,
        dataset_embedder: nn.Module,
        spacegroup_embedder: nn.Module,
        activation: Literal["SiLU", "ReLU", "SwiGLU"] = "SiLU",
        implementation: Literal["transformer", "modern_transformer"] = "modern_transformer",
        context_length: int = 2048,
        rope_base: Optional[int] = None,
        qk_layernorm: bool = True,
        use_sdpa: bool = True,
        jvp_attn: bool = False,
        cross_attention: bool = True,
        add_sinusoid_posenc: bool = True,
        concat_combine_input: bool = False,
        is_conservative: bool = False,
        sum_pool_energy: bool = False,
        separate_energy_force_transformers: bool = True,
        mask_material_coords: bool = True,
        custom_weight_init: Optional[
            Literal["none", "xavier", "kaiming", "orthogonal", "uniform", "eye", "normal"]
        ] = None,
        band_gap_embedder: Optional[nn.Module] = None,
        band_gap_input: bool = True,
        band_gap_per_block: bool = False,
        band_gap_output: bool = False,
        property_embedders: Optional[Mapping[str, nn.Module]] = None,
        property_per_block: bool = False,
        property_output: bool = False,
        joint_drop_prob: float = 0.0,
        **kwargs,
    ):
        super().__init__()

        if is_conservative and not jvp_attn:
            log.warning("JVP Flash Attention is recommended when predicting conservative forces.")

        # Coerce `custom_weight_init` to `None` if it is passed as a string
        if isinstance(custom_weight_init, str) and custom_weight_init.lower() == "none":
            custom_weight_init = None

        self.input_dim = spatial_dim + atom_dim
        self.time_dim = 1
        self.cond_dim = 7
        self.comb_input_dim = self.input_dim + self.time_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_aux_layers = num_aux_layers
        self.num_aux_mlip_layers = num_aux_mlip_layers
        self.implementation = implementation
        self.context_length = context_length
        self.jvp_attn = jvp_attn
        self.cross_attention = cross_attention
        self.add_sinusoid_posenc = add_sinusoid_posenc
        self.concat_combine_input = concat_combine_input
        self.is_conservative = is_conservative
        self.sum_pool_energy = sum_pool_energy
        self.separate_energy_force_transformers = separate_energy_force_transformers
        self.mask_material_coords = mask_material_coords
        self.custom_weight_init = custom_weight_init

        self.dataset_embedder = dataset_embedder
        self.spacegroup_embedder = spacegroup_embedder
        # Conditioning properties, each optional and independent. The band gap arguments are the
        # single-property form used by `lora_bandgap` / `fullft_bandgap`.
        if band_gap_embedder is not None:
            if property_embedders:
                raise ValueError("Give either `band_gap_embedder` or `property_embedders`, not both.")
            property_embedders = {"band_gap": band_gap_embedder}
            property_per_block, property_output = band_gap_per_block, band_gap_output
            property_input = band_gap_input
        else:
            property_embedders = dict(property_embedders or {})
            property_input = True
        self.property_names = list(property_embedders)
        for name, embedder in property_embedders.items():
            # Registered by name (`band_gap_embedder`, ...) so band gap checkpoints keep their keys
            setattr(self, f"{name}_embedder", embedder)
        self.property_input = property_input
        self.property_per_block = property_per_block
        self.property_output = property_output
        self.joint_drop_prob = joint_drop_prob
        for flag in ("property_per_block", "property_output"):
            if getattr(self, flag) and not self.property_names:
                raise ValueError(f"`{flag}` needs at least one property embedder.")
        if property_per_block and implementation != "modern_transformer":
            raise ValueError("`property_per_block` is only implemented for `modern_transformer`.")

        self.atom_type_embed = nn.Embedding(atom_dim, hidden_dim)
        self.pos_embed = nn.Linear(spatial_dim, hidden_dim, bias=False)
        self.frac_coords_embed = nn.Linear(spatial_dim, hidden_dim, bias=False)
        self.lengths_scaled_embed = nn.Linear(spatial_dim, hidden_dim, bias=False)
        self.angles_radians_embed = nn.Linear(spatial_dim, hidden_dim, bias=False)

        if self.add_sinusoid_posenc:
            self.positional_encoding = SinusoidEncoding(
                posenc_dim=hidden_dim, max_len=context_length
            )

        if self.concat_combine_input:
            self.combine_input = nn.Linear(self.cond_dim * hidden_dim, hidden_dim)

        self.time_encoding = TimeFourierEncoding(posenc_dim=hidden_dim, max_len=200)

        if activation == "SiLU":
            activation = nn.SiLU(inplace=False)
        elif activation == "ReLU":
            activation = nn.ReLU(inplace=False)
        elif activation == "SwiGLU":
            activation = SwiGLU()
        else:
            raise ValueError(f"Invalid activation: {activation}")

        transformer_class = (
            partial(
                ModernTransformer,
                context_length=context_length,
                rope_base=rope_base,
                qk_layernorm=qk_layernorm,
                use_sdpa=use_sdpa,
                jvp_attn=jvp_attn,
            )
            if implementation == "modern_transformer"
            else Transformer
        )
        if self.implementation in ("transformer", "modern_transformer"):
            self.transformer_norm = (
                nn.RMSNorm(hidden_dim)
                if self.implementation == "modern_transformer"
                else nn.Identity()
            )
            self.transformer = transformer_class(
                dim=hidden_dim,
                depth=num_layers,
                num_heads=num_heads,
                repr_layer=aux_layer,
            )
        else:
            raise ValueError(f"Invalid implementation: {self.implementation}")

        self.out_atom_types = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=False),
            nn.Linear(hidden_dim, atom_dim),
        )
        self.out_pos = nn.Sequential(
            # TODO: Maybe replace LayerNorm with RMSNorm
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, spatial_dim, bias=False),
        )
        self.out_frac_coords = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, spatial_dim, bias=False),
        )
        self.out_lengths_scaled = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, spatial_dim, bias=False),
        )
        self.out_angles_radians = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, spatial_dim, bias=False),
        )

        # Add cross attention layers
        if self.cross_attention:
            decoder_layer = partial(
                nn.TransformerDecoderLayer,
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                batch_first=True,
                norm_first=True,
            )
            if self.implementation == "modern_transformer":
                decoder_layer = partial(
                    ModernTransformerDecoderBlock,
                    dim=hidden_dim,
                    n_heads=num_heads,
                    context_length=context_length,
                    rope_base=rope_base,
                    qk_layernorm=qk_layernorm,
                    use_sdpa=use_sdpa,
                    jvp_attn=jvp_attn,
                )

            self.atom_types_cross_attention = decoder_layer()
            self.pos_cross_attention = decoder_layer()
            self.frac_coords_cross_attention = decoder_layer()
            self.lengths_scaled_cross_attention = decoder_layer()
            self.angles_radians_cross_attention = decoder_layer()

        # Add auxiliary task heads
        self.global_property_proj = (
            nn.Linear(hidden_dim, aux_hidden_dim, bias=False)
            if hidden_dim != aux_hidden_dim
            else nn.Identity()
        )
        self.global_energy_proj = (
            nn.Linear(hidden_dim, aux_mlip_hidden_dim, bias=False)
            if hidden_dim != aux_mlip_hidden_dim
            else nn.Identity()
        )
        self.atomic_forces_proj = (
            nn.Linear(hidden_dim, aux_mlip_hidden_dim, bias=False)
            if hidden_dim != aux_mlip_hidden_dim and self.separate_energy_force_transformers
            else nn.Identity()
        )

        if self.num_aux_layers > 0:
            if self.cross_attention:
                self.global_property_cross_attention = decoder_layer()

            self.global_property_transformer = transformer_class(
                dim=aux_hidden_dim,
                num_heads=num_heads,
                depth=num_aux_layers,
            )

        if self.num_aux_mlip_layers > 0:
            if self.cross_attention:
                self.global_energy_cross_attention = decoder_layer()
                if self.separate_energy_force_transformers:
                    self.atomic_forces_cross_attention = decoder_layer()

            self.global_energy_charge_proj = ChargeSpinEmbedding(
                embedding_type="pos_emb",
                embedding_target="charge",
                embedding_size=hidden_dim,
                grad=True,
                scale=1.0,
            )
            self.global_energy_spin_proj = ChargeSpinEmbedding(
                embedding_type="pos_emb",
                embedding_target="spin",
                embedding_size=hidden_dim,
                grad=True,
                scale=1.0,
            )

            self.global_energy_transformer = transformer_class(
                dim=aux_mlip_hidden_dim,
                num_heads=num_heads,
                depth=num_aux_mlip_layers,
            )
            if self.separate_energy_force_transformers:
                self.atomic_forces_transformer = transformer_class(
                    dim=aux_mlip_hidden_dim,
                    num_heads=num_heads,
                    depth=num_aux_mlip_layers,
                )

        self.global_property_head = nn.Linear(aux_hidden_dim, num_properties, bias=True)
        self.global_energy_head = nn.Linear(aux_mlip_hidden_dim, 1, bias=True)
        if not self.is_conservative:
            self.atomic_forces_head = nn.Linear(aux_mlip_hidden_dim, 3, bias=False)

        self.auxiliary_tasks = ["global_property", "global_energy", "atomic_forces"]

        # Initialize weights
        if self.custom_weight_init is not None:
            log.info(f"Initializing weights via {self.custom_weight_init} method.")
            self.apply(self._custom_weight_init)

        # Created after the custom init so it cannot overwrite their zero initialization. No bias:
        # a null property (zero embedding) then adds exactly nothing.
        for name in self.property_names:
            if self.property_per_block:
                block_proj = nn.ModuleList(
                    [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_layers)]
                )
                for proj in block_proj:
                    nn.init.zeros_(proj.weight)
                setattr(self, f"{name}_block_proj", block_proj)
            if self.property_output:
                output_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                nn.init.zeros_(output_proj.weight)
                setattr(self, f"{name}_output_proj", output_proj)

    # Aliases of the property flags, for the band-gap-only configs and their tests
    band_gap_input = property(
        lambda self: self.property_input, lambda self, v: setattr(self, "property_input", v)
    )
    band_gap_per_block = property(
        lambda self: self.property_per_block,
        lambda self, v: setattr(self, "property_per_block", v),
    )
    band_gap_output = property(
        lambda self: self.property_output, lambda self, v: setattr(self, "property_output", v)
    )

    def _property_conditioning(
        self, feats: Dict[str, Any], drop_all: Optional[torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor], Optional[List[torch.Tensor]], Optional[torch.Tensor]]:
        """Embed every property present in `feats` and sum their contributions.

        Args:
            feats: Conditioning features; property `name` is used if `feats` has it.
            drop_all: Optional (B,) bool of samples whose properties are all nulled (joint CFG drop).

        Returns:
            (embeddings by name, input term (B, C), per-block terms [(B, C)] * num_layers, output
            term (B, C)); a term is None when no property is present or its path is off.
        """
        embeds = {
            name: getattr(self, f"{name}_embedder")(feats[name], self.training, drop_mask=drop_all)
            for name in self.property_names
            if name in feats
        }
        if not embeds:
            return embeds, None, None, None
        cond_sum = sum(embeds.values()) if self.property_input else None
        layer_cond = None
        if self.property_per_block:
            layer_cond = [
                sum(getattr(self, f"{name}_block_proj")[k](emb) for name, emb in embeds.items())
                for k in range(self.num_layers)
            ]
        out_term = None
        if self.property_output:
            out_term = sum(getattr(self, f"{name}_output_proj")(emb) for name, emb in embeds.items())
        return embeds, cond_sum, layer_cond, out_term

    @typecheck
    def _custom_weight_init(self, module: nn.Module):
        """Initialize the weights of the module with a custom method.

        Args:
            module: The module to initialize.
        """
        for name, param in module.named_parameters():
            if "weight" in name and param.data.dim() >= 2:
                if self.custom_weight_init == "xavier":
                    nn.init.xavier_uniform_(param)
                elif self.custom_weight_init == "kaiming":
                    nn.init.kaiming_uniform_(param)
                elif self.custom_weight_init == "orthogonal":
                    nn.init.orthogonal_(param)
                elif self.custom_weight_init == "uniform":
                    nn.init.uniform_(param)
                elif self.custom_weight_init == "eye":
                    nn.init.eye_(param)
                elif self.custom_weight_init == "normal":
                    nn.init.normal_(param)
                else:
                    raise ValueError(f"Invalid custom weight init: {self.custom_weight_init}")

    @typecheck
    def forward(
        self,
        x: (
            Tuple[
                Int["b m v"],  # type: ignore - atom_types
                Float["b m 3"],  # type: ignore - pos
                Float["b m 3"],  # type: ignore - frac_coords
                Float["b 1 3"],  # type: ignore - lengths_scaled
                Float["b 1 3"],  # type: ignore - angles_radians
            ]
            | List[torch.Tensor]
        ),
        t: (
            Tuple[
                Float[" b"],  # type: ignore - atom_types_t
                Float[" b"],  # type: ignore - pos_t
                Float[" b"],  # type: ignore - frac_coords_t
                Float[" b"],  # type: ignore - lengths_scaled_t
                Float[" b"],  # type: ignore - angles_radians_t
            ]
            | List[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]
        ),
        feats: Dict[str, Tensor],
        padding_mask: Bool["b m"],  # type: ignore
        **kwargs: Any,
    ) -> Tuple[
        Tuple[
            Float["b m v"],  # type: ignore - atom_types
            Float["b m 3"],  # type: ignore - pos
            Float["b m 3"],  # type: ignore - frac_coords
            Float["b 1 3"],  # type: ignore - lengths_scaled
            Float["b 1 3"],  # type: ignore - angles_radians
        ],
        Tuple[
            Float["b 1 p"],  # type: ignore - global_property
            Float["b 1 1"],  # type: ignore - global_energy
            Float["b m 3"],  # type: ignore - atomic_forces
        ],
    ]:
        """Forward pass of the module.

        Args:
            x: Tuple or list of input tensors for each modality:
                atom_types: Atom types tensor (B, M, V), where V is the number of atom types.
                pos: Atom positions tensor (B, M, 3).
                frac_coords: Fractional coordinates tensor (B, M, 3).
                lengths_scaled: Scaled lengths tensor (B, 1, 3).
                angles_radians: Angles in radians tensor (B, 1, 3).
            t: Tuple or list of time tensors for each modality:
                atom_types_t: Time t for atom types (B,).
                pos_t: Time t for positions (B,).
                frac_coords_t: Time t for fractional coordinates (B,).
                lengths_scaled_t: Time t for lengths (B,).
                angles_radians_t: Time t for angles (B,).
            feats: Features for conditioning including:
                dataset_idx: Dataset index for each sample.
                spacegroup: Spacegroup index for each sample.
                token_is_periodic: Whether each token corresponds to a periodic sample (B, M).
            padding_mask: True if padding token, False otherwise (B, M).
            kwargs: Any additional keyword arguments.

        Returns:
            A tuple containing output velocity fields for each modality as an inner tuple
            and auxiliary task outputs as another inner tuple.
        """
        atom_types, pos, frac_coords, lengths_scaled, angles_radians = x
        atom_types_t, pos_t, frac_coords_t, lengths_scaled_t, angles_radians_t = t

        device = padding_mask.device
        batch_size, seq_len = padding_mask.shape

        dataset_idx = feats["dataset_idx"]
        spacegroup = feats["spacegroup"]

        token_is_periodic = feats["token_is_periodic"].unsqueeze(-1)
        sample_is_periodic = token_is_periodic.any(-2, keepdim=True)

        # Ensure atom positions are masked out for periodic samples and the
        # remaining continuous modalities are masked out for non-periodic samples
        frac_coords = frac_coords * token_is_periodic
        lengths_scaled = lengths_scaled * sample_is_periodic
        angles_radians = angles_radians * sample_is_periodic
        # Optionally mask Euclidean coordinates for materials
        if self.mask_material_coords:
            pos = pos * ~token_is_periodic

        real_mask = 1 - padding_mask.int()
        global_mask = real_mask.any(-1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)

        embed_atom_types = self.atom_type_embed(atom_types.argmax(dim=-1))
        embed_pos = self.pos_embed(pos)
        embed_frac_coords = self.frac_coords_embed(frac_coords)
        embed_lengths_scaled = self.lengths_scaled_embed(lengths_scaled)
        embed_angles_radians = self.angles_radians_embed(angles_radians)

        if self.add_sinusoid_posenc:
            embed_posenc = self.positional_encoding(batch_size=batch_size, seq_len=seq_len)
        else:
            embed_posenc = torch.zeros(batch_size, seq_len, self.hidden_dim, device=device)

        modals_t = torch.cat(
            [
                t.unsqueeze(-1)
                for t in [atom_types_t, pos_t, frac_coords_t, lengths_scaled_t, angles_radians_t]
            ],
            dim=-1,
        )
        embed_time = (
            self.time_encoding(modals_t.reshape(-1))
            .reshape(batch_size, modals_t.shape[1], -1)
            .mean(-2)
        )  # (B, C), average over modalities
        # Joint CFG drop: null every property and the dataset token together, so the fully
        # unconditional state that shared guidance compares against is well covered in training
        drop_all = None
        if self.training and self.joint_drop_prob > 0:
            drop_all = torch.rand(batch_size, device=device) < self.joint_drop_prob
            own_drop = torch.rand(batch_size, device=device) < self.dataset_embedder.dropout_prob
            embed_dataset = self.dataset_embedder(
                dataset_idx, self.training, force_drop_ids=(drop_all | own_drop).long()
            )  # (B, C)
        else:
            embed_dataset = self.dataset_embedder(dataset_idx, self.training)  # (B, C)
        embed_spacegroup = self.spacegroup_embedder(spacegroup, self.training)  # (B, C)
        embed_cond_sum = embed_time + embed_dataset + embed_spacegroup
        # Computed once, so the input, every block and the output see the same CFG dropout draw
        _, prop_cond_sum, prop_layer_cond, prop_out_term = self._property_conditioning(
            feats, drop_all
        )
        if prop_cond_sum is not None:
            embed_cond_sum = embed_cond_sum + prop_cond_sum
        embed_conditions = embed_cond_sum.unsqueeze(-2)  # (B, 1, C)

        assert all(
            embed.shape == (batch_size, seq_len, self.hidden_dim)
            for embed in [
                embed_atom_types,
                embed_pos,
                embed_frac_coords,
                embed_posenc,
            ]
        ), f"Embedding shapes are inconsistent. Shapes: {[embed.shape for embed in [embed_atom_types, embed_pos, embed_frac_coords, embed_posenc]]}"

        if self.concat_combine_input:
            embed_lengths_scaled = embed_lengths_scaled.repeat(1, seq_len, 1)
            embed_angles_radians = embed_angles_radians.repeat(1, seq_len, 1)
            embed_conditions = embed_conditions.repeat(1, seq_len, 1)
            h_in = torch.cat(
                [
                    embed_atom_types,
                    embed_pos,
                    embed_frac_coords,
                    embed_lengths_scaled,
                    embed_angles_radians,
                    embed_posenc,
                    embed_conditions,
                ],
                dim=-1,
            )
            assert h_in.shape == (
                batch_size,
                seq_len,
                self.cond_dim * self.hidden_dim,
            ), f"h_in.shape: {h_in.shape}"
            h_in = self.combine_input(h_in)
            assert h_in.shape == (
                batch_size,
                seq_len,
                self.hidden_dim,
            ), f"h_in.shape: {h_in.shape}"
        else:
            h_in = (
                embed_atom_types
                + embed_pos
                + embed_frac_coords
                + embed_lengths_scaled
                + embed_angles_radians
                + embed_posenc
                + embed_conditions
            )
        h_in = h_in * real_mask.unsqueeze(-1)

        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).repeat(batch_size, 1)
        attention_kwargs = {"pos_ids": pos_ids}

        if self.implementation == "transformer":
            attention_kwargs.pop("pos_ids")

        if self.implementation in ("transformer", "modern_transformer"):
            h_in = self.transformer_norm(h_in)
            if prop_layer_cond is not None:
                # Null (NaN / empty / dropped) properties embed to zero, so they add nothing here
                attention_kwargs["layer_cond"] = [
                    term.unsqueeze(-2) * real_mask.unsqueeze(-1) for term in prop_layer_cond
                ]
            h_out, h_aux = self.transformer(h_in, padding_mask=padding_mask, **attention_kwargs)
            attention_kwargs.pop("layer_cond", None)
        else:
            raise ValueError(f"Invalid implementation: {self.implementation}")

        h_out = h_out * real_mask.unsqueeze(-1)

        if prop_out_term is not None:
            # Residual: the decoders' query carries the conditions directly (zero for nulls)
            h_out = h_out + prop_out_term.unsqueeze(-2) * real_mask.unsqueeze(-1)

        if self.cross_attention:
            h_atom = self.atom_types_cross_attention(
                h_out,
                h_in,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
                **attention_kwargs,
            )
            h_pos = self.pos_cross_attention(
                h_out,
                h_in,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
                **attention_kwargs,
            )
            h_frac_coords = self.frac_coords_cross_attention(
                h_out,
                h_in,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
                **attention_kwargs,
            )
            h_lengths_scaled = self.lengths_scaled_cross_attention(
                h_out,
                h_in,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
                **attention_kwargs,
            )
            h_angles_radians = self.angles_radians_cross_attention(
                h_out,
                h_in,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
                **attention_kwargs,
            )

            out_atom_types = self.out_atom_types(h_atom)
            out_pos = self.out_pos(h_pos)
            frac_coords = self.out_frac_coords(h_frac_coords)
            lengths_scaled = self.out_lengths_scaled(h_lengths_scaled.mean(-2, keepdim=True))
            angles_radians = self.out_angles_radians(h_angles_radians.mean(-2, keepdim=True))

        else:
            out_atom_types = self.out_atom_types(h_out)
            out_pos = self.out_pos(h_out)
            frac_coords = self.out_frac_coords(h_out)
            lengths_scaled = self.out_lengths_scaled(h_out.mean(-2, keepdim=True))
            angles_radians = self.out_angles_radians(h_out.mean(-2, keepdim=True))

        h_global_property = h_aux
        h_global_energy = h_aux
        h_atomic_forces = h_aux

        if self.num_aux_layers > 0:
            if self.cross_attention:
                h_global_property = self.global_property_cross_attention(
                    h_aux,
                    h_in,
                    tgt_key_padding_mask=padding_mask,
                    memory_key_padding_mask=padding_mask,
                    **attention_kwargs,
                )

            h_global_property = self.global_property_transformer(
                self.global_property_proj(h_global_property),
                padding_mask=padding_mask,
                **attention_kwargs,
            )
        else:
            h_global_property = self.global_property_proj(h_global_property)

        if self.num_aux_mlip_layers > 0:
            if self.cross_attention:
                h_global_energy = self.global_energy_cross_attention(
                    h_aux,
                    h_in,
                    tgt_key_padding_mask=padding_mask,
                    memory_key_padding_mask=padding_mask,
                    **attention_kwargs,
                )
                h_atomic_forces = (
                    self.atomic_forces_cross_attention(
                        h_aux,
                        h_in,
                        tgt_key_padding_mask=padding_mask,
                        memory_key_padding_mask=padding_mask,
                        **attention_kwargs,
                    )
                    if self.separate_energy_force_transformers
                    else h_global_energy
                )

            ce = self.global_energy_charge_proj(feats["charge"])
            se = self.global_energy_spin_proj(feats["spin"])

            cse = ce.unsqueeze(-2) + se.unsqueeze(-2)  # (B, 1, C)
            h_global_energy = h_global_energy + cse

            h_global_energy = self.global_energy_transformer(
                self.global_energy_proj(h_global_energy),
                padding_mask=padding_mask,
                **attention_kwargs,
            )
            if self.separate_energy_force_transformers:
                h_atomic_forces = h_atomic_forces + cse
                h_atomic_forces = self.atomic_forces_transformer(
                    self.atomic_forces_proj(h_atomic_forces),
                    padding_mask=padding_mask,
                    **attention_kwargs,
                )
            else:
                h_atomic_forces = h_global_energy
        else:
            h_global_energy = self.global_energy_proj(h_global_energy)
            h_atomic_forces = self.atomic_forces_proj(h_atomic_forces)

        h_global_property_pooled = h_global_property.mean(-2, keepdim=True)
        h_global_energy_pooled = (
            h_global_energy.sum(-2, keepdim=True)
            if self.sum_pool_energy
            else h_global_energy.mean(-2, keepdim=True)
        )

        global_property = self.global_property_head(h_global_property_pooled) * global_mask
        global_energy = self.global_energy_head(h_global_energy_pooled) * global_mask
        if self.is_conservative:
            # Compute conservative atomic forces as negative gradient of global energy w.r.t. 3D coordinates
            # NOTE: No need to explicitly include grad_outputs in the autograd call, since we're summing up the energies anyway
            atomic_forces = -torch.autograd.grad(
                global_energy.sum(), pos, create_graph=True, retain_graph=True
            )[0] * real_mask.unsqueeze(-1)
        else:
            atomic_forces = self.atomic_forces_head(h_atomic_forces) * real_mask.unsqueeze(-1)

        pred_modals = (
            out_atom_types * real_mask.unsqueeze(-1),  # (B, M, V=self.vocab_size)
            out_pos * real_mask.unsqueeze(-1) * ~token_is_periodic,  # (B, M, 3)
            frac_coords * real_mask.unsqueeze(-1) * token_is_periodic,  # (B, M, 3)
            lengths_scaled * global_mask * sample_is_periodic,  # (B, 1, 3)
            angles_radians * global_mask * sample_is_periodic,  # (B, 1, 3)
        )
        pred_aux_outputs = (
            global_property,  # (B, 1, P)
            global_energy,  # (B, 1, 1)
            atomic_forces,  # (B, M, 3)
        )

        return pred_modals, pred_aux_outputs

    @typecheck
    def forward_with_cfg(
        self,
        x: (
            Tuple[
                Int["b m v"],  # type: ignore - atom_types
                Float["b m 3"],  # type: ignore - pos
                Float["b m 3"],  # type: ignore - frac_coords
                Float["b 1 3"],  # type: ignore - lengths_scaled
                Float["b 1 3"],  # type: ignore - angles_radians
            ]
            | List[torch.Tensor]
        ),
        t: (
            Tuple[
                Float[" b"],  # type: ignore - atom_types_t
                Float[" b"],  # type: ignore - pos_t
                Float[" b"],  # type: ignore - frac_coords_t
                Float[" b"],  # type: ignore - lengths_scaled_t
                Float[" b"],  # type: ignore - angles_radians_t
            ]
            | List[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]
        ),
        feats: Dict[str, Tensor],
        padding_mask: Bool["b m"],  # type: ignore
        cfg_scale: float,
        cfg_weights: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> Tuple[
        Tuple[
            Float["b m v"],  # type: ignore - atom_types
            Float["b m 3"],  # type: ignore - pos
            Float["b m 3"],  # type: ignore - frac_coords
            Float["b 1 3"],  # type: ignore - lengths_scaled
            Float["b 1 3"],  # type: ignore - angles_radians
        ],
        Tuple[
            Float["b 1 p"],  # type: ignore - global_property
            Float["b 1 1"],  # type: ignore - global_energy
            Float["b m 3"],  # type: ignore - atomic_forces
        ],
    ]:
        """Forward pass of TransformerModule, but also batches the unconditional forward pass for
        classifier-free guidance.

        NOTE: Assumes batch x's and class labels are ordered such that the first half are the conditional
        samples and the second half are the unconditional samples.

        Args:
            x: Tuple or list of input tensors for each modality:
                atom_types: Atom types tensor (B, M, V), where V is the number of atom types.
                pos: Atom positions tensor (B, M, 3).
                frac_coords: Fractional coordinates tensor (B, M, 3).
                lengths_scaled: Scaled lengths tensor (B, 1, 3).
                angles_radians: Angles in radians tensor (B, 1, 3).
            t: Tuple or list of time tensors for each modality:
                atom_types_t: Time t for atom types (B,).
                pos_t: Time t for positions (B,).
                frac_coords_t: Time t for fractional coordinates (B,).
                lengths_scaled_t: Time t for lengths (B,).
                angles_radians_t: Time t for angles (B,).
            feats: Features for conditioning including:
                dataset_idx: Dataset index for each sample.
                spacegroup: Spacegroup index for each sample.
                token_is_periodic: Whether each token corresponds to a periodic sample (B, M).
            padding_mask: True if padding token, False otherwise (B, M).
            cfg_scale: Classifier-free guidance scale.
            kwargs: Any additional keyword arguments.

        Returns:
            A tuple containing output velocity fields for each modality as an inner tuple
            and auxiliary task outputs as another inner tuple.
        """
        # The batch is K consecutive copies [S | ... | ∅] whose conditioning features differ; the
        # first copy's state is used for all K, and the K predictions are combined linearly
        # (default: [cond | uncond] with weights [s, 1 - s], i.e. uncond + s (cond - uncond))
        weights = list(cfg_weights) if cfg_weights is not None else [cfg_scale, 1.0 - cfg_scale]
        num_copies = len(weights)
        n = len(x[0]) // num_copies
        first_x = tuple(x_[:n] for x_ in x)
        combined_x = tuple(torch.cat([x_] * num_copies, dim=0) for x_ in first_x)
        model_out, model_aux_out = self.forward(
            combined_x,
            t,
            feats,
            padding_mask,
            **kwargs,
        )

        def combine(out: torch.Tensor) -> torch.Tensor:
            parts = torch.split(out, n, dim=0)
            guided = sum(w * part for w, part in zip(weights, parts))
            return torch.cat([guided] * num_copies, dim=0)

        eps = [combine(modal) for modal in model_out]
        eps_aux = [combine(aux) for aux in model_aux_out]
        return tuple(eps), tuple(eps_aux)
