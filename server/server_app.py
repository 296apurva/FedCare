import csv, os
import torch
from torch.utils.data import DataLoader
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from baseline.data import list_images, split_train_val, XrayDataset
from baseline.model import get_model
from baseline.train import evaluate
from configs import fl_config as cfg

app = ServerApp()
LOG_PATH = f"{cfg.RESULTS_DIR}/federated_rounds.csv"

def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Check the global model on the validation set after every round."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(pretrained=False)
    model.load_state_dict(arrays.to_torch_state_dict())
    model.to(device)

    _, val_items = split_train_val(list_images(f"{cfg.DATA_DIR}/train"))
    loader = DataLoader(XrayDataset(val_items), batch_size=cfg.BATCH_SIZE,
                        shuffle=False, num_workers=0)
    loss, acc, f1 = evaluate(model, loader, device)

    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["round", "clients", "val_loss", "val_acc", "val_f1"])
        w.writerow([server_round, cfg.NUM_CLIENTS,
                    round(float(loss), 4), round(float(acc), 4), round(float(f1), 4)])
    return MetricRecord({"val_loss": float(loss), "val_acc": float(acc), "val_f1": float(f1)})

@app.main()
def main(grid: Grid, context: Context) -> None:
    if os.path.exists(LOG_PATH):
        os.remove(LOG_PATH)                       # fresh log for each run

    torch.manual_seed(cfg.SEED)
    global_model = get_model(pretrained=True)     # starting global model
    arrays = ArrayRecord(global_model.state_dict())

    strategy = FedAvg(fraction_evaluate=0.0)      # FedAvg, weighted by num-examples

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": cfg.LR}),
        num_rounds=cfg.NUM_ROUNDS,
        evaluate_fn=global_evaluate,
    )
    torch.save(result.arrays.to_torch_state_dict(), cfg.FINAL_MODEL_PATH)
