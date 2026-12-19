# Data: CraftSight Minecraft

Source: https://huggingface.co/datasets/Krows7/CraftSight-Minecraft

The code retrieves only selected annotated screenshots and the official `full_train.csv`, `full_val.csv`, and `full_test.csv` metadata files. It does not download the 61,221 unlabeled images. 

## Obtaining the data

The experiment uses dataset revision `1c74ae3a8e33c16c7daf4e9fc57a830e7f9d95df`. 

To download all eligible labeled screenshots and metadata without training the models, run:

```bash
python run.py --all-images --download-only --revision 1c74ae3a8e33c16c7daf4e9fc57a830e7f9d95df
```

The downloaded data files are stored locally in `data/cache/` so that they do not need to be downloaded each time the program runs, although this directory is excluded from the GitHub repository.

