"""Conditional-latency ablation: zero the child representation before child_proj."""
import torch

from necm_execution import ExecutionContinuationNet
from reproduce_main import restore_export
from run_necm_converged import save_atomic, trusted_load


def remove_child_condition(_module, args):
    return (torch.zeros_like(args[0]),)


class NoChildNet(ExecutionContinuationNet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.child_proj.register_forward_pre_hook(remove_child_condition)


def restore_no_child(path, device):
    return restore_export(path, device, model_class=NoChildNet)


def export_no_child(folder, dataset, vocabulary, prior):
    """Export the locally trained best model without scoring TEST."""
    saved = trusted_load(folder / "necm_trainer_latest.pt")
    if not saved.get("finished", False) or saved["dataset"] != dataset:
        raise ValueError(f"{folder}: no completed trainer checkpoint for {dataset}")
    if saved["vocab"] != vocabulary.id_to_token or saved["entries"] != vocabulary.entries:
        raise ValueError(f"{folder}: checkpoint vocabulary differs from TRAIN")
    save_atomic(folder / "necm_model.pt", {
        "state_dict": saved["best_state"],
        "vocab": saved["vocab"],
        "entries": saved["entries"],
        "args": saved["params"],
        "extent_cap": saved["extent_cap"],
        "duration_eb": {
            "df": prior.df,
            "shrink": prior.shrink,
            "floor": prior.floor,
            "moments": [(list(key), moment.n, moment.s, moment.q) for key, moment in prior.stats.items()],
        },
    })
