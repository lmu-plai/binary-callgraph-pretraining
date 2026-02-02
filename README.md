# Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context

This repository contains the code and the final data for the ICPC '26 paper "Pretraining on Call Graphs: When Binary
Analysis Tasks Profit From Context". See below for more details.

## Setup

In addition to the modules listed in the `requirements.txt` file, the following steps are necessary to set up the
project:
* Install PostgreSQL and create a database. The connection parameters need to be updated in `ida_datasets/ida_db.py`.
* Install IDA Pro and update the path to the IDA installation in `ida_datasets/populate_ida_db.sh`.
* Download PfastreXML via the instructions available [here](http://manikvarma.org/code/PfastreXML/download.html).
* Download and extract the BinaryCorp dataset available via the [jTrans repository](https://github.com/vul337/jTrans) to
  `ida_datasets/` and run `ida_datasets/restructure_dataset_folders.py` to prepare it for preprocessing (see
  `ida_datasets/binary_processor.py`).
* To use the jTrans model, please copy the `jtrans_tokenizer` folder from [here](https://github.com/vul337/jTrans) and
  the `jTrans-pretrain` folder from [here](https://cloud.vul337.team:8443/s/tM5qGQPJa6iynCf) to
  `models_pretrained/jTrans/`.
* To import CLAP preprocessing, download
  [this preprocessing script](https://github.com/Hustcw/CLAP/blob/main/scripts/process_asm.py) to
  `ida_datasets/process_asm.py`.
* To access code from `ida_datasets/` in `bin_func_gnn/`: In the command line, run `export
  PYTHONPATH=/path/to/ida-datasets` (or add that to `~/.bashrc`).

## Scripts

This repository is divided into two main parts: the dataset and database management scripts in `ida_datasets/` and the
training, evaluation, and exploratory analysis scripts in `bin_func_gnn/`.

### Dataset and Database Management

* **Database interface:** `ida_db.py` offers a variety of functions to access and update the PostgreSQL database, incl.
  the creation of all tables.
* **BinaryCorp preprocessing:** `populate_ida_db.sh` is a batch script to run `binary_processor.py`, which extracts all
  necessary information from the BinaryCorp dataset and populates the database. It executes `ida_preprocessor.py` for
  each binary in conjunction IDA Pro. Afterward, the CLAP and jTrans embeddings can be computed using
  `embedding_calculator.py`.
* **Paper dataset preprocessing:** Create the dataset via `bcsd_dataset_builder.py` and extend it with subgraphs and
  statistics using `bcsd_dataset_extender.py`. To create a training and validation split, use `train_val_splitter.py`
  and update the database with `bcsd_dataset_train_val_updater.py` (see `binary_corp_split/` for our split, which
  retains the original BinaryCorp train and test split).
* **Helpers:** `jtrans.py` and `utils.py` provide a simple interface to access the jTrans components at
  `models_pretrained/` and torch devices, respectively.

### Training, Evaluation, and Exploratory Analysis

* **Model training:** `bin_func_gnn.py` trains the GNN models on binary similarity detection (BCSD) to enhance the
  function embeddings of pretrained models with contextual information from the call graph.
* **Model evaluation:** Models can be evaluated on BCSD using `model_evaluator_bcsd.py`. For function labeling (XFL)
  and compiler optimization detection (COD), first prepare the data using `prepare_embeddings_for_downstream_task.py`
  and `{task}/prepare_bcsd_dataset_for_{task}_eval.py`, where `{task}` is `xfl` or `cod`. The evaluation can then be
  performed using `model_evaluator_{task}.py`. For XFL, the model evaluator as well as the helper scripts in `xfl/` were
  copied and adapted from the [refactored XFL repository](https://github.com/lmu-plai/xfl/tree/main/xfl-r). The results
  for all models and tasks can be found in `results/results_{task}.csv` and plotted using
  `plots/task_results_plotter.py`.
* **Exploratory analysis:** Use `group_results_calculator.py` to compute the results across different dimensions of the
  dataset. `group_results_db.py` extends the database interface incl. a function to create these tables. They are
  accessed by `plots/group_results_plotter.py` to plot the results across the sliced dataset. A CSV export of the tables
  for each task can be found in `results/group_results_{task}__db_export.csv`.
* **Helpers:** `contrastive_utils.py` provides functions used by several training and evaluation scripts. The BCSD
  scripts access the dataset of function pairs via `binary_twin_func_dataset.py`. Lastly, `plots/plot_utils.py` ensures
  consistent styling of plots.

## Notes

* While most scripts support experiments on non-stripped binaries via the `stripped` argument, the paper exclusively
  focuses on stripped binaries. This is reflected in the default arguments of the scripts.
* Once the database is initialized, it is recommended to set up the following SQL indexes in addition to the primary
  keys:
  * Table `binary_functions`: `binary_functions_binary_id_vaddr_key`
  * Table `bcsd_dataset`/`bcsd_dataset_stripped`: `bcsd_dataset_stripped_pair_id_index`,
    `bcsd_dataset_stripped_dataset_split_split_id_uindex`, `bcsd_dataset_stripped_pair_id_dataset_split_uindex`,
    `bcsd_dataset_stripped_func_id_first_index`

## Citation

This repository contains the code and the final data for the ICPC '26 paper "Pretraining on Call Graphs: When Binary
Analysis Tasks Profit From Context". If you use these scripts, please cite our work:

```
@inproceedings{icpc26-callgraphs,
  author    = {Valenzuela, Samuel and Kinder, Johannes},
  title     = {Pretraining on Call Graphs: When Binary Analysis Tasks Profit From Context},
  booktitle = {Proceedings of the 34th IEEE/ACM International Conference on Program Comprehension},
  series    = {ICPC '26},
  year      = {2026},
  location  = {Rio de Janeiro, Brazil},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  doi       = {10.1145/3794763.3794795},
  isbn      = {979-8-4007-2482-4}
}
```
