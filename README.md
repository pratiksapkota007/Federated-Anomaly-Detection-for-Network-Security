# Federated Learning for Anomaly Detection, UNSW NB15

This repository demonstrates classical deep learning and simple federated learning baselines for network intrusion detection using the UNSW NB15 dataset. It includes binary classification baselines, a 1D CNN and a DNN, a FedAvg loop over multiple clients, and multiclass experiments under IID and non IID client partitions.

The code has been kept minimal and framework friendly so it is easy to extend, reproduce, and compare. No external FL framework is required.

## Contents

- `federated learning for anamoly.ipynb`, main notebook used to run all experiments
- Binary classification, 1D CNN over tabular features, balanced subset, 1500 attack and 1500 normal, stratified split
- Binary classification, DNN over one hot and scaled features
- Federated learning, simple FedAvg over 5 clients for binary labels
- Multiclass IID federated baseline using a DNN and one hot labels
- Non IID client splitter, uneven sizes with dominant class trios per client, ready to plug into the multiclass trainer

> Note, file names, dataset paths, and exact hyperparameters can be changed from the notebook cells. The code assumes the dataset CSVs are available locally.

## Datasets

- **UNSW NB15** CSVs, for example `UNSW-NB15_1.csv` for binary label experiments and `UNSW-NB_new.csv` for multiclass experiments
- Expected columns include `Label` for the target and several categorical columns, `proto`, `state`, `service`, along with numerical features
- The preprocessing scripts drop identifier and time columns for learning, `srcip`, `dstip`, `Stime`, `Ltime`, and drop `attack_cat` when running binary classification

You can obtain UNSW NB15 from the official source and export to CSV. Place the CSV files next to the notebook or update the paths in the cells.

## Environment setup

Create a fresh environment and install the minimal dependencies.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows, .venv\Scripts\activate
pip install -r requirements.txt
```

If you do not use `requirements.txt`, install the essentials directly.

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn
```

Tested with Python 3.11, TensorFlow 2.15 plus compatible Keras inside TensorFlow.

## Data preprocessing

- Strip accidental whitespace in column names
- Balance for binary runs by sampling 1500 attack and 1500 normal, then shuffle
- One hot encode categoricals with `OneHotEncoder(handle_unknown="ignore")`
- Standardize numeric columns using `StandardScaler`
- Merge numeric and categorical matrices with `np.hstack`
- For CNN, expand features to shape `[samples, features, 1]`

## Models

### Binary CNN over tabular features

- Input shape, `(num_features, 1)` after `expand_dims`
- Two Conv1D blocks with `MaxPooling1D` and `BatchNormalization`
- Dense, Dropout, and a final sigmoid
- Optimizer, Adam, loss, binary cross entropy

### Binary DNN

- Dense blocks with `BatchNormalization` and `Dropout`
- Final sigmoid for binary label

### Federated learning, FedAvg, binary

- Split train set across `num_clients` clients, equal contiguous shards
- Each client trains the same DNN locally for `local_epochs`
- Server aggregates with simple mean over corresponding weights (FedAvg)
- All clients and the global model synchronize to the aggregated weights each round

A typical run on a balanced 3k sample split, 5 clients, local epochs 5, 50 global rounds, batch size 64, produced test accuracy around 0.998 on the held out test set. Your numbers will vary with random seeds, sampling, and TensorFlow version.

### Multiclass IID federated baseline

- Encodes integer labels with `LabelEncoder`, uses `to_categorical` for one hot targets
- DNN with softmax output and categorical cross entropy
- Same FedAvg loop as above, evaluates global model after each round
- Includes confusion matrix and a classification report

### Multiclass non IID splitter

- Example generator for 10 clients with uneven sizes, range 3000 to 5000
- Each client is assigned three dominant classes (60 percent quota), the remainder covers the other classes (40 percent)
- Produces per client class histograms, ready to be passed to the same federated training loop

You can switch aggregation to weighted averaging by client sample counts. Replace the simple mean with a weighted mean using each client’s number of samples.

## How to run

1. Put `UNSW-NB15_1.csv` and or `UNSW-NB_new.csv` in the project root, or update paths in the notebook
2. Open and execute `federated learning for anamoly.ipynb` cell by cell
3. For quick binary baselines, run the CNN or DNN sections
4. For federated experiments, run the federated training loop after the preprocessing cell
5. For multiclass, run the IID or non IID splitter then the multiclass trainer

## Notes and gotchas

- If you see `UserWarning: Do not pass input_dim to Dense in Sequential`, it is safe, you can switch to an explicit `Input` layer if you prefer
- If `pandas` warns about mixed dtypes while loading, add `low_memory=False` to `read_csv`, or supply an explicit `dtype` dict
- If `pip install -r requirements.txt` fails because the file is not present, use the minimal set in the requirements section below

## Minimal requirements

See `requirements.txt`, contents:

```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
tensorflow>=2.13
matplotlib>=3.7
seaborn>=0.13
```

## Reproducibility checklist

- Fix random seeds at NumPy and TensorFlow if you need strict repeatability
- Keep the same `random_state` in `sample` and `train_test_split`
- Pin exact versions in `requirements.txt` or a lock file

## License

Add a license of your choice, for example MIT, Apache 2.0, or BSD 3 Clause.

## Citation

If you use UNSW NB15, please cite the original dataset creators. Add your own paper or report here when available.
