"""
Hybrid of the HyperNEAT-inspired prototype and gradient descent.

The architecture is identical to ``HyperNEAPrototype``: a small CPPN (the
"genome", 771 numbers for the default sizes) is queried with the coordinates
of every pair of substrate neurons to generate all weights of a fixed
one-hidden-layer network. The only difference is how the CPPN is optimised:

* ``hypernea_proto``  -> the genome is evolved (no gradients).
* ``hypernea_hybrid`` -> the genome is trained by back-propagation with Adam.
  The loss gradient flows from the classifier output, through the decoded
  substrate weights, into the CPPN parameters.

Because evolution and gradient descent then optimise *the same* parameter
vector under the same data and split, the pair isolates the effect of the
optimiser. ``init_checkpoint`` can also start gradient descent from an evolved
genome (evolve first, then fine-tune), which is the plan's "fine-tune best
candidates" step.
"""

from pathlib import Path
from typing import Dict, Optional

import torch

from src.models.hypernea_proto import HyperNEAPrototype

GENOME_KEYS = ("cppn_w1", "cppn_b1", "cppn_w2", "cppn_b2", "cppn_w3", "cppn_b3", "weight_scale", "bias_scale")


class HyperNEAHybrid(HyperNEAPrototype):
    """HyperNEAPrototype whose CPPN genome is learned by gradient descent."""

    def __init__(
        self,
        classes: int,
        input_channels: int = 2,
        window_size: int = 256,
        hidden_size: int = 32,
        cppn_hidden: int = 24,
        init_checkpoint: Optional[str | Path] = None,
    ):
        super().__init__(
            classes=classes,
            input_channels=input_channels,
            window_size=window_size,
            hidden_size=hidden_size,
            cppn_hidden=cppn_hidden,
        )
        # The prototype freezes its genome (requires_grad=False) because evolution
        # never needs gradients. Unfreezing it is what turns evolution into GD.
        for name in GENOME_KEYS:
            getattr(self, name).requires_grad_(True)

        if init_checkpoint is not None:
            self.load_genome_from_checkpoint(init_checkpoint)

    def load_genome_from_checkpoint(self, checkpoint: str | Path) -> None:
        """Copy the genome from a saved hypernea_proto/hypernea_hybrid state_dict.

        Coordinate buffers are rebuilt from this model's own sizes, so the
        checkpoint only has to agree on the CPPN width (cppn_hidden).
        """
        state = torch.load(Path(checkpoint), map_location="cpu")
        missing = [k for k in GENOME_KEYS if k not in state]
        if missing:
            raise KeyError(f"{checkpoint} is not a HyperNEA checkpoint (missing {missing})")
        with torch.no_grad():
            for name in GENOME_KEYS:
                getattr(self, name).copy_(state[name])
        self.invalidate_cache()
        print(f"Initialised hybrid genome from {checkpoint}")

    def train(self, mode: bool = True):
        # Switching between train and eval mode must never reuse weights decoded
        # before the last optimiser step.
        self.invalidate_cache()
        return super().train(mode)

    def decoded_parameters(self, device: torch.device) -> Dict[str, torch.Tensor]:
        # While gradients are needed (training, or adversarial attacks that
        # differentiate through the model) decode on every call so the graph
        # connects the loss to the CPPN. Without gradients, reuse the cache.
        if self.training or torch.is_grad_enabled():
            return self._decode(device)
        return super().decoded_parameters(device)
