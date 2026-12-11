from typing import Sequence

from lightning import LightningModule
from lightning.pytorch.callbacks.finetuning import BaseFinetuning
from torch.optim import Optimizer


class FreezeModules(BaseFinetuning):
    """Freeze the named submodules of `pl_module.model`; everything else keeps training.

    For full fine-tuning: DDP (with `find_unused_parameters=false`) aborts on the first step if
    any trainable parameter gets no gradient, and heads whose loss is switched off get none.
    Freezing them keeps their pretrained values and costs nothing, where turning on DDP's
    unused-parameter search would slow every step. `BaseFinetuning.setup` applies this before
    the strategy wraps the model in DDP, so DDP never registers the frozen parameters.

    Args:
        modules: Dotted names relative to `pl_module.model`, e.g. `model.global_energy_head`.
    """

    def __init__(self, modules: Sequence[str]):
        super().__init__()
        self.modules = list(modules)

    def freeze_before_training(self, pl_module: LightningModule) -> None:
        root = pl_module.model
        for name in self.modules:
            self.freeze(root.get_submodule(name), train_bn=False)  # raises if a name is wrong

    def finetune_function(
        self, pl_module: LightningModule, epoch: int, optimizer: Optimizer
    ) -> None:
        pass
