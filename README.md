# FedCare: Federated Learning for Chest X-ray Diagnosis

Semester V prototype for **CS24300 Project-I**, Department of Computer Science & Engineering, BIT Mesra, Off-Campus Jaipur.

**Team:** Apurva Karan (BTech/25015/24), Anshika Shukla (BTech/25106/24)
**Mentor:** Dr. Neeraj Sharma

> **Not for clinical use.** This is a student research prototype. It gives no privacy or security guarantees yet.

---

## What this project does

Several simulated hospitals each hold a slice of a chest X-ray dataset. They train a pneumonia classifier together with **Federated Averaging (FedAvg)**. Only model weights go to the server. The images stay with each hospital. We compare the federated model with a normal model trained on all the data in one place (the **centralized baseline**).

```
Kaggle dataset -> preprocess -> train / val / test split
        |
        +--> Centralized baseline (ResNet18) ------------> test evaluation
        |
        +--> 3 simulated hospitals (even split)
                 local training -> weights to server -> FedAvg -> new global model
                 (repeat for several rounds, log metrics every round) -> test evaluation
```

**In scope this semester:** data pipeline, centralized baseline, federated training with FedAvg (simulation), round-by-round logging, comparison.
**Not yet done (planned for later semesters):** differential privacy, secure aggregation, encrypted communication, attack simulations, a second dataset across hospitals, Docker deployment, database logging, dashboard.

---

## Results (Kaggle Chest X-Ray Pneumonia, held-out test set of 624 images)

Each setup was run several times, because single runs vary a lot on this dataset.

| | Centralized baseline (3 runs) | Federated, FedAvg, 3 hospitals (4 runs) |
|---|---|---|
| Accuracy, mean (range) | 0.809 (0.779 to 0.837) | 0.830 (0.795 to 0.862) |
| F1-score, mean (range) | 0.868 (0.850 to 0.884) | 0.880 (0.859 to 0.900) |
| Healthy X-rays wrongly called pneumonia, mean (range) | 118 (101 to 138) | 105 (85 to 127) |
| Pneumonia cases missed (out of 390) | 0 to 2 | 0 to 2 |

**Reading the results**

- The ranges overlap, so the two approaches perform **comparably**. We do not claim that either is better.
- Both models find almost every pneumonia case but wrongly flag many healthy X-rays. Class imbalance in the training data (about 74% pneumonia) is a likely cause.
- Validation scores (about 99%) were far higher than test scores. The validation set is cut from the training folder by image, not by patient, so it is optimistic.
- Federated training reached about 99% validation F1 after the first round.
- Communication: the model is 42.69 MB. Each hospital downloads and uploads it once per round, so a 3-hospital, 3-round run moves roughly 768 MB (calculated from the model size, not measured).

![Test results per run](results/comparison_repeats.png)

<details>
<summary>All individual runs</summary>

| Run | Accuracy | F1 | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|
| Baseline | 0.837 | 0.884 | [[133, 101], [1, 389]] |
| Baseline, seed 43 | 0.779 | 0.850 | [[96, 138], [0, 390]] |
| Baseline, seed 44 | 0.812 | 0.869 | [[119, 115], [2, 388]] |
| Federated (server not seeded) | 0.862 | 0.900 | [[149, 85], [1, 389]] |
| Federated, seed 42 | 0.795 | 0.859 | [[107, 127], [1, 389]] |
| Federated, seed 43 | 0.859 | 0.898 | [[148, 86], [2, 388]] |
| Federated, seed 44 | 0.803 | 0.864 | [[111, 123], [0, 390]] |

Positive class = PNEUMONIA. The raw numbers are in `results/*.json` and the per-round logs in `results/federated_rounds_*.csv`.

</details>

---

## Repository structure

```
FedCare/
├── baseline/     data.py, model.py, train.py   centralized baseline
├── client/       partition.py, client_app.py   hospital split + federated client
├── server/       server_app.py                 FedAvg server, per-round logging
├── configs/      fl_config.py                  federated settings
├── results/      JSON and CSV results, charts
├── notebooks/    Colab notebooks used to run experiments
├── logging/      reserved for later (per-round metrics are currently logged to results/*.csv)
├── requirements.txt
└── README.md
```

- `baseline/data.py`: lists images, makes the train/validation split, preprocesses images.
- `baseline/model.py`: ResNet18 (ImageNet-pretrained) with a 2-class output layer.
- `baseline/train.py`: one training epoch, and evaluation (loss, accuracy, F1).
- `client/partition.py`: shuffles the training data with a fixed seed and deals it out to the hospitals.
- `client/client_app.py`: one hospital. It receives the global model, trains on its own images, and returns weights plus its image count.
- `server/server_app.py`: runs FedAvg, checks the global model on the validation set after every round, writes the log, saves the final model.

---

## Dataset

**Kaggle: Chest X-Ray Images (Pneumonia)**, from Paul Mooney's Kaggle upload (data originally from Kermany et al., 2018). The data is **not stored in this repository**. Please follow the dataset's terms on Kaggle.

| Folder | NORMAL | PNEUMONIA |
|---|---|---|
| train | 1,341 | 3,875 |
| val (original, not used) | 8 | 8 |
| test | 234 | 390 |

- **Our split:** 15% of the original train folder becomes the validation set (seed 42), giving **4,434 train / 782 validation / 624 test**. The original `val` folder has only 16 images, so we do not use it.
- **Hospitals:** the 4,434 training images are shuffled and divided into 3 equal parts of 1,478 images (an even, IID split). Validation and test sets are not divided.
- **Data checks:** 0 broken files, 30 groups of exact duplicate files, 0 duplicates shared between train, val and test.
- **Preprocessing:** resize to 224 x 224, grayscale copied to 3 channels, convert to tensor, normalize with ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225). No data augmentation.

---

## Settings

| Setting | Value |
|---|---|
| Model | ResNet18, ImageNet-pretrained, 2 output classes |
| Loss / optimizer | Cross-entropy, Adam, learning rate 1e-4 |
| Batch size | 32 |
| Baseline | 3 epochs on all training data, best validation F1 checkpoint kept |
| Federated | 3 hospitals, 3 rounds, 1 local epoch per round, FedAvg weighted by number of images |
| Federated evaluation | Global model checked on the validation set each round; test set used once at the end |
| Hardware / software tested | Google Colab, T4 GPU, Python 3.13, Flower 1.44.0 |

---

## How to run (Google Colab)

### 1. Colab setup
1. Open Colab and choose **Runtime, Change runtime type, T4 GPU**.
2. In the Colab **Secrets** panel (key icon), add these secrets and turn on **Notebook access**:
   - `Github_Token`: a GitHub fine-grained token with **Contents: Read and write** on this repository (only needed while the repo is private)
   - `KAGGLE_API_TOKEN`: your Kaggle API token
3. Never paste tokens into notebooks or commit them.

### 2. Setup cell (run at the start of every session)
```python
!pip install -q "flwr[simulation]"

from google.colab import userdata
import os
token = userdata.get('Github_Token')
USER = "296apurva"
if not os.path.exists('/content/fedcare'):
    !git clone https://{token}@github.com/{USER}/FedCare.git fedcare
%cd /content/fedcare

os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
if not os.path.exists('/content/data/chest_xray'):
    !pip install -q --upgrade kaggle
    !mkdir -p /content/data
    !kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p /content/data --unzip
```

Colab forgets everything when a session ends, so run this cell again each time. Push your work to GitHub before closing.

### 3. Centralized baseline
```python
import sys, random, copy, torch, torch.nn as nn
sys.path.append("/content/fedcare")
from torch.utils.data import DataLoader
from baseline.data import list_images, split_train_val, XrayDataset
from baseline.model import get_model
from baseline.train import train_one_epoch, evaluate

random.seed(42); torch.manual_seed(42)
base = "/content/data/chest_xray"
device = "cuda"

train_items, val_items = split_train_val(list_images(f"{base}/train"))
train_loader = DataLoader(XrayDataset(train_items), batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(XrayDataset(val_items), batch_size=32, shuffle=False, num_workers=2)

model = get_model().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

best_f1, best_state = -1, None
for epoch in range(1, 4):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)
    print(f"Epoch {epoch}: train loss {train_loss:.3f} | val acc {val_acc:.3f} | val F1 {val_f1:.3f}")
    if val_f1 > best_f1:
        best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())

# Final test evaluation (use the test set once)
model.load_state_dict(best_state)
test_loader = DataLoader(XrayDataset(list_images(f"{base}/test")),
                         batch_size=32, shuffle=False, num_workers=2)
print("TEST loss, acc, F1:", evaluate(model, test_loader, device))
```

### 4. Federated training (Flower simulation)
Settings (number of hospitals, rounds, local epochs, learning rate) are in `configs/fl_config.py`.
```python
import os, sys
os.environ["PYTHONPATH"] = "/content/fedcare:" + os.environ.get("PYTHONPATH", "")
sys.path.append("/content/fedcare")

from flwr.simulation import run_simulation
from client.client_app import app as client_app
from server.server_app import app as server_app
from configs import fl_config as cfg

run_simulation(
    server_app=server_app,
    client_app=client_app,
    num_supernodes=cfg.NUM_CLIENTS,
    backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.3}},
)
```
This takes about 4 to 5 minutes for 3 rounds. Per-round validation metrics are written to `results/federated_rounds.csv`, and the final global model is saved to `/content/federated_final.pt` (not committed, see `.gitignore`).

To test the final federated model, load `/content/federated_final.pt` into `get_model(pretrained=False)` and call `evaluate(...)` on the test loader, as in the baseline step.

---

## Reproducibility notes

- Seeds are fixed for the data split (42) and the starting federated model. The very first federated run was done before the server was seeded.
- GPU training and data shuffling still add some randomness, so repeated runs give slightly different numbers. This is why results are reported as a mean and a range.
- The test set was used only for final numbers. No settings were tuned on it.

---

## Limitations

- The validation split is by image, not by patient, so validation scores are optimistic.
- Both models lean towards predicting pneumonia (many false alarms on healthy X-rays).
- The hospitals are simulated on one machine with an even (IID) data split. Real hospitals differ in size, equipment and patient mix.
- No privacy or security protection: sending model weights is not a privacy guarantee, and nothing is encrypted.
- Only a small number of repeated runs, so the means are rough.
- The datasets differ from those named in the SRS (CheXpert, MIMIC-CXR), which require access approval.
- Docker was not used, because Docker cannot run inside Colab. Flower's simulation mode is used instead.
- Flower reports that `run_simulation` is deprecated in favour of the `flwr run` command. It still works in version 1.44.0.
- The NIH Chest X-ray dataset (Hugging Face) is being handled separately by the second team member and is not covered here.

---

## Roadmap (Semesters VI to VII)

- Differential privacy and secure aggregation
- Encrypted client-server communication
- Model inversion, membership inference and poisoning attack simulations, and defences
- Uneven (non-IID) hospital data, and a second dataset across hospitals
- Patient-level splits, class balancing, data augmentation
- Docker containers for the server and each hospital
- PostgreSQL/MySQL logging and a monitoring dashboard

---

## References

- B. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," AISTATS, 2017 (FedAvg).
- D. J. Beutel et al., "Flower: A friendly federated learning research framework," arXiv:2007.14390, 2020.
- K. He et al., "Deep residual learning for image recognition," CVPR, 2016 (ResNet).
- D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," Cell, 2018 (source of the Kaggle pneumonia data).
