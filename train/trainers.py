"""Lightning helpers shared by the AE and flow training: progress bar, trainer factory, optimizer."""
import lightning as L
import torch


SHOW = ("train_loss", "val_loss", "val_w2")   # metrics shown on the progress bar and printed after each validation

class LossBar(L.pytorch.callbacks.TQDMProgressBar):
    """Lightning's progress bar, with the losses added (the lab code logs them without prog_bar=True)."""
    def get_metrics(self, trainer, pl_module):
        m = super().get_metrics(trainer, pl_module)
        m.update({k: f"{float(v):.4f}" for k, v in trainer.callback_metrics.items() if k in SHOW})
        return m

class PrintEpoch(L.Callback):
    """One line per validation, so the history stays visible after the bar moves on."""
    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        m = trainer.callback_metrics
        print(f"epoch {trainer.current_epoch}: " + ", ".join(f"{k}={float(m[k]):.4f}" for k in SHOW if k in m))

def make_trainer(out_dir, epochs, monitor, patience, accel, val_every=1, accumulate=1, limit_val=1.0):
    ckpt = L.pytorch.callbacks.ModelCheckpoint(dirpath=out_dir / "checkpoints", filename="best",
                                               monitor=monitor, mode="min", save_last=True)
    stop = L.pytorch.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=patience)
    trainer = L.Trainer(max_epochs=epochs, accelerator=accel, devices=1,
                        callbacks=[ckpt, stop, LossBar(refresh_rate=10), PrintEpoch()],
                        logger=L.pytorch.loggers.CSVLogger(out_dir, name="", version=""),
                        check_val_every_n_epoch=val_every, accumulate_grad_batches=accumulate,
                        limit_val_batches=limit_val, gradient_clip_val=1.0, log_every_n_steps=10)
    return trainer, ckpt


def adamw(params, lr, weight_decay):
    """AdamW that survives LitFMCond.configure_optimizers, which rebuilds the optimizer as
    type(opt)(params, **opt.defaults). On recent torch, AdamW.defaults contains
    `decoupled_weight_decay`, which AdamW() itself rejects. Adam with
    decoupled_weight_decay=True is the same algorithm and rebuilds cleanly."""
    params = list(params)
    try:
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, decoupled_weight_decay=True)
    except TypeError:   # older torch: plain AdamW is fine there
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
