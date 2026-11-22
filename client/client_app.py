import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from baseline.data import list_images, split_train_val, XrayDataset
from baseline.model import get_model
from baseline.train import train_one_epoch
from client.partition import split_into_clients
from configs import fl_config as cfg

app = ClientApp()

def load_partition(partition_id):
    items = list_images(f"{cfg.DATA_DIR}/train")
    train_items, _ = split_train_val(items)      # same split as the baseline
    parts = split_into_clients(train_items, n_clients=cfg.NUM_CLIENTS, seed=cfg.PARTITION_SEED)
    return parts[partition_id]

@app.train()
def train(msg: Message, context: Context):
    partition_id = context.node_config["partition-id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # start from the global model sent by the server
    model = get_model(pretrained=False)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    model.to(device)

    # this hospital's own images only
    items = load_partition(partition_id)
    loader = DataLoader(XrayDataset(items), batch_size=cfg.BATCH_SIZE,
                        shuffle=True, num_workers=0)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=msg.content["config"]["lr"])
    loss = 0.0
    for _ in range(cfg.LOCAL_EPOCHS):
        loss = train_one_epoch(model, loader, optimizer, criterion, device)

    # send back only the weights and a few numbers, never the images
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": float(loss),
                                 "num-examples": len(items)}),
    })
    return Message(content=content, reply_to=msg)
