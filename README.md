## Running the Program
### Install Dependencies
```bash
python -m pip install -r requirements.txt
```
### Run the Analysis
```bash
python run.py --all-images --ae-epochs 30 --cnn-epochs 40 --seed 42 --cam-seed 42 --cam-variants 5 --cpu --revision 1c74ae3a8e33c16c7daf4e9fc57a830e7f9d95df
```
This command automatically downloads the CraftSight dataset, trains the models, and generates the figures and results using the same settings as my analysis. The revision refers to the version of the database I used. 

The figures are saved in `figures/`, and the numerical results are saved in `results/`.


## Problem Statement
When a bot plays Minecraft, it needs to analyze its surroundings and use this information to decide what action to take. The way it views its surroundings is integral to the decisions it makes. I wanted to explore this first step of how machine learning models view Minecraft, particularly how they recognize danger, and whether compressing images allows models to make these predictions using less visual information.

However, machine learning models may associate environmental features with danger rather than recognizing actual hazards. For instance, a dark cave may be associated with hostile mobs without actually containing any. I wanted to investigate whether models learn to distinguish actual hazards from their surrounding environments and whether this ability is affected by image compression.

This project focuses on two main questions:
- **How does image compression affect classification performance?**
- **Do models recognize actual hazards or rely on environmental associations?**

## Data Set
I used the publicly available [CraftSight Minecraft dataset](https://huggingface.co/datasets/Krows7/CraftSight-Minecraft). The dataset contains Minecraft gameplay screenshots with labels describing the hazards and environmental features present in each image. For the purposes of this analysis, I maintained the following variables from the database: 

| Screenshot | `label_hostile_present` | `label_lava` | `label_drop_off` | `label_dark_cave` | `label_sky_visible` | `label_open_surface` | `danger` (constructed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ![Minecraft screenshot](figures/418_fighting%20%28115%29.webp) | 1 | 0 | 0 | 0 | 1 | 0 | 1 |

Since the original dataset does not have a general danger variable, I constructed one using three existing hazard labels. If at least one of the variables `label_hostile_present`, `label_lava`, or `label_drop_off` has a value of 1, `danger` will have a value of 1. If all three have a value of 0, `danger` will have a value of 0.

The Craftsight dataset uses -1 to indicate an unknown label. I excluded screenshots with no confirmed hazards and at least one unknown hazard label, since I could not determine whether these screenshots were dangerous or safe.

I also kept the environmental variables (`label_dark_cave`, `label_sky_visible`, and `label_open_surface`) to later investigate whether the models associate certain environmental features with danger.

After removing 53 screenshots with ambiguous danger labels, I was left with 2,770 screenshots:

| Data split | Total screenshots | Dangerous | Safe |
|---|---:|---:|---:|
| Training | 1,928 | 182 | 1,746 |
| Validation | 415 | 86 | 329 |
| Testing | 427 | 72 | 355 |
| **Total** | **2,770** | **340** | **2,430** |

I used the same training, validation, and testing splits across all of the models I tested to ensure a fair comparison. I also resized the screenshots to 64 × 36 pixels to reduce computational costs. Since each pixel has three RGB color channels, each screenshot is represented by 6,912 pixel values.

## Algorithms 
I compared five approaches, starting with a simple baseline and moving towards more complex models. 

| Model | Purpose |
|---|---|
| Majority-class baseline | Establish a benchmark |
| Logistic regression | Evaluate classification using raw pixel values |
| PCA + logistic regression | Investigate linear image compression |
| Autoencoder + logistic regression | Investigate nonlinear image compression |
| CNN | Investigate spatial feature learning |

### Majority-Class Baseline


The majority-class baseline establishes a benchmark for the other models. The baseline ignores all visual information and always predicts the most common class in the training dataset.

Since only 9.4% of the training screenshots contain danger, the baseline always predicts safe. So despite not detecting any of the hazards, it achieves 83.1% accuracy on the test set.

Because of this class imbalance, I also used balanced accuracy to evaluate the models:

$$
\text{Balanced Accuracy} = \frac{\text{True Positive Rate} + \text{True Negative Rate}}{2}
$$

Since the majority-class baseline always predicts safe, its true positive rate is 0% and its true negative rate is 100%.

$$
\text{Balanced Accuracy} = \frac{0 + 1}{2} = 0.5 = 50\%
$$

Balanced accuracy prevents models from appearing to perform well by just predicting the majority class. The baseline's balanced accuracy of 50% will also serve as a benchmark for the other models.
### Logistic Regression
I chose logistic regression as my first model to investigate how well danger can be identified using the entire resized image before introducing dimensionality reduction.

I flattened each screenshot into a vector of 6,912 RGB pixel values. Logistic regression learns a weight for each feature and applies the sigmoid function to their weighted sum to produce a danger score.

$$
\hat{p} = \sigma(\mathbf{w}^T\mathbf{x}+b)
$$

I implemented logistic regression using scikit-learn:

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=500,
        random_state=42
    )
)
```

I used `StandardScaler` to standardize the input features and `class_weight="balanced"` to account for the class imbalance in the training data. The model predicts danger if the resulting score is at least 0.5.

### Principal Component Analysis (PCA)
I chose PCA to investigate how much visual information is necessary to recognize danger. Rather than giving logistic regression all 6,912 pixel values, I used PCA to project the images onto a smaller number of principal directions.

$$
\mathbf{z} = V_k^T(\mathbf{x}-\boldsymbol{\mu})
$$

PCA preserves the directions of greatest variance across images without considering the danger labels. I wanted to investigate whether the information preserved through PCA is sufficient for recognizing hazards, since the features that explain the most variance may not be the most relevant to classification. For instance, differences in brightness between a forest and a cave may account for more variance than a small hostile mob appearing in the image.

I implemented PCA using scikit-learn and compared four embedding dimensions: 8, 16, 32, and 64.

```python
dims = [8, 16, 32, 64]

pca = PCA(
    n_components=max(dims),
    svd_solver="randomized",
    random_state=seed
)

pca_train = pca.fit_transform(x_train)
pca_val = pca.transform(x_val)
pca_test = pca.transform(x_test)
```

For each dimension, I retained the corresponding number of principal components and trained logistic regression on the resulting representations. PCA was fitted using only the training images.

### Autoencoder 

I wanted to compare PCA with an autoencoder to see if nonlinear compression preserves more useful information for recognizing hazards than linear compression.

An autoencoder consists of an encoder that compresses the image into a smaller embedding and a decoder that attempts to reconstruct the original image from this embedding. Unlike PCA, the autoencoder uses neural networks with nonlinear activation functions, allowing it to potentially learn more complex relationships between features.

I implemented a four-layer autoencoder using PyTorch and trained separate autoencoders with embedding dimensions of 8, 16, 32, and 64 to compare them against PCA at the same dimensions. Each autoencoder was trained for 30 epochs using mean squared reconstruction error and the Adam optimizer with a learning rate of 0.001.

After training each autoencoder to reconstruct the images, I used the encoder to generate compressed embeddings and trained logistic regression on these embeddings to predict danger.

By using the same embedding dimensions and classification algorithm for PCA and the autoencoder, I can compare how useful their compressed representations are for recognizing hazards, rather than comparing two different classifiers. Neither method uses the danger labels when learning its compressed representation.


### Convolutional Neural Network (CNN)

I chose a CNN to investigate whether learning spatial relationships within images improves hazard recognition. While the previous models operate on flattened images or compressed representations, convolutional layers learn local visual patterns while preserving information about where these patterns occur.

The CNN was implemented using PyTorch with five convolutional layers. The values in each of the 64 resulting feature maps are averaged, producing a vector of 64 features. A final linear layer then combines these features to predict danger.

```python
self.features = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(16, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.Conv2d(64, 64, kernel_size=3, padding=1),
    nn.ReLU(),

    nn.Conv2d(64, 64, kernel_size=3, padding=1),
    nn.ReLU()
)

self.classifier = nn.Linear(64, 1)
```

The convolutional layers allow the model to learn and combine local visual patterns into more complex features. Unlike PCA and the autoencoder, the CNN learns its representations directly through the task of classifying danger.

I trained the CNN with five convolutional layers using 3 × 3 kernels and the Adam optimizer with a learning rate of 0.001. The model was trained for 40 epochs with a batch size of 64 using weighted binary cross-entropy as the loss function. I weighted the loss function to account for the smaller number of dangerous screenshots in the training data.

Another reason I chose a CNN was to generate class activation maps, which allows us to examine which regions of a screenshot contribute positively to the model's danger prediction. 


### Model Comparison and Evaluation

To ensure a fair comparison, I used the same image preprocessing and training, validation, and testing splits across all models. I compared PCA and autoencoder embeddings at the same dimensions and used the same logistic regression implementation for all three LR approaches.

I used validation balanced accuracy to select the best embedding dimension for PCA and the autoencoder, as well as the best CNN checkpoint. Both compression methods selected 64-dimensional representations, and the CNN checkpoint was selected at epoch 36.

I evaluated the final models on the held-out test set using:
- **Accuracy:** The proportion of screenshots classified correctly.
- **Balanced accuracy:** Average performance across dangerous and safe screenshots.
- **Hazard recall:** The proportion of screenshots containing each hazard that were classified as dangerous.
- **Environmental false-positive rates:** How often models incorrectly predict danger under different environmental conditions.

Results 
## Results

### Overall Model Performance

![Model Performance](figures/01_model_performance.png)

| Model | Accuracy | Balanced Accuracy |
|---|---:|---:|
| Majority-class baseline | 83.1% | 50.0% |
| Raw pixels + LR | 85.5% | 69.7% |
| PCA + LR | 70.7% | 71.3% |
| Autoencoder + LR | 70.0% | 71.5% |
| CNN | 65.6% | 60.5% |

While logistic regression on raw pixels had the highest accuracy, it only performed slightly better than the majority-class baseline in terms of accuracy. When looking at balanced accuracy, both PCA and the autoencoder performed better than logistic regression on raw pixels.

In addition to looking at the overall performance of each model, I wanted to see if certain hazards were more difficult for the models to recognize. For instance, logistic regression on raw pixels was able to classify 78% of screenshots containing hostile mobs as dangerous, but only 27% of screenshots containing fall hazards. With PCA and the autoencoder, this increased to 66% and 71%, respectively.

Surprisingly, the CNN had the lowest balanced accuracy out of the four trained models, despite being the most complex model.

### How does image compression affect classification performance?

![Embedding Dimensions](figures/02_embedding_dimensions.png)

For both PCA and the autoencoder, increasing the number of dimensions generally improved classification performance. At 8 dimensions, both models performed only slightly better than the majority-class baseline, indicating that some of the information relevant to recognizing danger was lost through compression.

When comparing the two methods of compression, I initially thought that the autoencoder would perform better given its ability to learn nonlinear relationships. However, PCA had a higher validation balanced accuracy at each of the four dimensions I tested.

### Do models recognize actual hazards or rely on environmental associations?

#### Class Activation Maps

![Class Activation Maps](figures/03_class_activation_maps_seed_45.png)

Aside from classification performance, I also wanted to look at what the CNN was picking up on in each screenshot when making its predictions.

In the first screenshot, despite correctly classifying the image as dangerous, the CNN highlighted the sword rather than the zombie.A possible learned association the model may have made is between holding swords and fighting dangerous mobs.  

There is a similar pattern in the third and fourth screenshots, where the CNN highlights items held by the player. In the third screenshot, the model associates a water bucket with danger, while in the fourth, it overlooks the creeper.

These examples suggest that the CNN may have learned associations between certain items and danger, rather than learning to recognize the hazards themselves. 


#### Environmental Associations

![Environmental False Positives](figures/04_environment_false_positives.png)

To further explore this question, I wanted to see if the models were more likely to incorrectly predict danger in certain Minecraft environments. To do this, I compared false positive rates across screenshots with and without dark caves, visible skies, and open surfaces.

For instance, PCA incorrectly classified around 43% of safe screenshots containing dark caves as dangerous, compared to 29% of safe screenshots without dark caves.

While I initially thought that the models would be more likely to associate darkness with danger, this was not the case for every model. The CNN, for example, incorrectly classified around 48% of safe screenshots with a visible sky as dangerous, compared to 23% of those without a visible sky.

Although we cannot conclude that these environmental features directly cause incorrect predictions, the differences in false positive rates suggest that models learn different associations between the Minecraft environment and danger, even in the absence of actual hazards.

## Conclusion and Limitations
In terms of image compression, I found that a large portion of the original pixel features could be reduced without sacrificing classification performance. I also found that more complex models did not necessarily perform better, with PCA outperforming the autoencoder on the validation set and logistic regression outperforming the CNN.

When recognizing actual hazards, the class activation maps and differences in false positive rates suggest that models may learn associations between danger and other visual features, such as the surrounding environment or items held by the player.

One of the main limitations of this project was the size and distribution of the dataset. Only around 9.4% of the training screenshots were labeled as dangerous, making it more difficult for the models to learn what constitutes danger. Additionally, there were only five screenshots containing lava in the test set, so even though the CNN achieved 100% recall for lava, it is difficult to generalize this result.

Another limitation is how I defined danger - while I constructed the danger variable based on three hazards, danger in Minecraft is more complex and often depends on the player's circumstances and surroundings.

##AI Usage Disclaimer 
I used ChatGPT and Codex to assist with generating, editing, and debugging the code for this project. 
