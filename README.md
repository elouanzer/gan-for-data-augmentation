# Gan for Data Augmentation - Credit Card Fraud

This project explores the use of **Generative Adversarial Networks (GANs)** to generate synthetic tabular data and tackle extreme class imbalance in fraud detection.

The experiments are conducted on the widely used [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data). This dataset presents a massive imbalance, with frauds accounting for only **0.17%** of the transactions:

![distribution](assets/class_distribution.png)

Since the dataset is fully anonymized, contains only numerical features, and has no missing values, the primary engineering focus of this project is pure generative modeling and evaluation. I tested and compared two architectures:
- A traditional **Vanilla GAN**
- A **Wasserstein GAN with Gradient Penalty (WGAN-GP)**

*During my research, I found a new type of interesting GAN: the CTGAN. This one seems to be particulary efficient to handle categorial data, which is not the case of the selected dataset for this study, but I wanted to mention it. Research papers about WGAN, WGAN-GP and CTGAN can be found in the References section if you want more details.*

## Project Architecture

* `data/`: Used data in csv.
* `models/`: Saved models.
* `notebooks/`: Notebooks for studying.
* `scripts/`: Executable entry points for training and evaluation.
* `src/`: Main source code package.
* `tests/`: Unit tests.

## Results

To rigorously evaluate the quality of the synthetic data, I did not just look at generative metrics (like KS-Test or Correlation MAE). I injected the generated frauds back into the training set at different ratios (from a 0.0 baseline to a perfect 50/50 class balance) and evaluated the impact on three different classifiers: **LightGBM**, **Logistic Regression**, and **Support Vector Machine (SVM)**.

Feel free to check the `notebooks/` folder for the detailed performance curves of Recall, Precision, and PR-AUC. To summarize the results, testing the synthetic data up to a perfect 50/50 balance revealed several highly valuable insights regarding tabular data augmentation:

1. **The "Micro-Dosing" Sweet Spot (0.1 Ratio):** 
   For robust models like LightGBM and SVM, the most significant performance boost (F1-Score) did not happen at class parity. It occurred when adding a very small fraction of synthetic data (about 10% of the volume required for a 50/50 split). A tiny, targeted "nudge" is enough to refine decision boundaries and drastically reduce false positives.
2. **The 50/50 Balance Trap:** 
   Pushing the dataset to a perfect 50/50 equilibrium severely degraded the models' overall reliability. Flooding the feature space with hundreds of thousands of synthetic frauds made the classifiers overly aggressive. While Recall remained high, Precision plummeted, causing unacceptable false-positive rates.
3. **Classic GAN > WGAN-GP (Variance matters):** 
   Counter-intuitively for tabular data, the Classic GAN significantly outperformed the mathematically stricter WGAN-GP. My interpretation is that the WGAN-GP suffered from partial mode collapse, generating highly realistic but repetitive frauds that flatlined model learning. The Classic GAN injected the necessary variance to help classifiers learn broader rules.
4. **Linear vs. Tree-Based Sensitivity:** 
   Simple models like Logistic Regression are completely blind without augmentation due to the 99.83% majority weight. For them, data augmentation is mandatory to shift the hyperplane and unlock Recall. Conversely, tree-based models (LightGBM) already handle imbalance well and only require minimal synthetic injection to optimize their leaves.

## Next steps

While GANs are fascinating, the AI landscape is shifting. During this project, I wondered if **Tabular Foundation Models** could be used for this specific issue. Architectures based on Attention mechanisms and zero-shot inference might be perfect for tabular generation.

Thus, I made some research about this idea and I discovered several recent papers tackling this, and delving into them may be one of my next project:
- TabDDPM: Modelling Tabular Data with Diffusion Models
- Language Models are Realistic Tabular Data Generators
- REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers

## Key Takeaways

Here is a summary of what I have learned during this project:
- Delved into recent research about GAN and the generation of tabular data.
- Implemented a traditional GAN and a WGAN with gradient penalty.
- Understood that, for unbalanced use cases, injecting synthetic data can help the model to learn the patterns in the data, but it is not a solution for every use case and model. 
- Improved my skills in PyTorch by implementing GANs from scratch.

## References

GAN references:
```bibtex
@article{2017wgan,
  title={Wasserstein GAN},
  author={Martin Arjovsky, Soumith Chintala, Léon Bottou},
  year={2017},
  url={https://arxiv.org/abs/1701.07875}
}
@article{2017wgangp,
  title={Improved Training of Wasserstein GANs},
  author={Ishaan Gulrajani, Faruk Ahmed, Martin Arjovsky, Vincent Dumoulin, Aaron Courville},
  year={2017},
  url={https://arxiv.org/abs/1704.00028}
}
@article{2019ctgan,
  title={Modeling Tabular data using Conditional GAN},
  author={Lei Xu, Maria Skoularidou, Alfredo Cuesta-Infante, Kalyan Veeramachaneni},
  year={2019},
  url={https://arxiv.org/abs/1907.00503}
}
```

Next steps references:
```bibtex
@article{2022tabddpm,
  title={TabDDPM: Modelling Tabular Data with Diffusion Models},
  author={Akim Kotelnikov, Dmitry Baranchuk, Ivan Rubachev, Artem Babenko},
  year={2022},
  url={https://arxiv.org/abs/2209.15421}
}
@article{2022great,
  title={Language Models are Realistic Tabular Data Generators},
  author={Vadim Borisov, Kathrin Seßler, Tobias Leemann, Martin Pawelczyk, Gjergji Kasneci},
  year={2022},
  url={https://arxiv.org/abs/2210.06280}
}
@article{2023realtabformer,
  title={REaLTabFormer: Generating Realistic Relational and Tabular Data using Transformers},
  author={Aivin V. Solatorio, Olivier Dupriez},
  year={2023},
  url={https://arxiv.org/abs/2210.06280}
}
```