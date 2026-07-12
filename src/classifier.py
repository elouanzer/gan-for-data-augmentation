import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
from lightgbm import early_stopping
from sklearn.model_selection import train_test_split

from src.data import generate_fake_frauds


def train_lgb_with_early_stopping(
        model_class,
        X_train,
        y_train,
        val_size=0.1,
        max_estimators=1000,
        eval_metrics="aucpr",
        stopping_rounds=25,
        random_state=1234
    ):
    """
    Train a LGB model with early stopping.
    
    Args:
        model_class (class from lgbm): class of the model to train.
        X_train (pd.DataFrame): X for train.
        y_train (pd.Series): y for train.
        test_size (float, between 0 and 1): the validation proportion for early stopping.
        n_estimators (int, > 0): maximum number of trees in the model.
        eval_metrics (str): metrics to use for early stopping.
        stopping_rounds (int, > 0): number of rounds before early stopping.
        random_state (int): set one for experiment reproduction.
    Returns:
        classifier (model_class): a trained model.
    """
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train, y_train, test_size=val_size, stratify=y_train, random_state=random_state
    )

    classifier = model_class(
        random_state=random_state, 
        n_estimators=max_estimators,
    )
    
    classifier.fit(
        X_train_final, 
        y_train_final,
        eval_set=[(X_val, y_val)],
        eval_metric=eval_metrics,
        callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False)]
    )

    return classifier

def sklearn_full_training_loop(
        model_class,
        ratios,
        X_train,
        y_train,
        G_gan,
        G_wgan,
        device,
    ):
    """
    The full loop training of a sklearn model with different data augmentation ratios.
    
    Args:
        model_class (from sklearn): class of the model to train.
        ratios (list of float between 0 and 1): list of ratios for data augmentation (0 = no augmentation, 1 = the data will be perfectly balanced).
        X_train (pd.DataFrame): X for train.
        y_train (pd.Series): y for train.
        G_gan (nn.Module): a data generator.
        G_wgan (nn.Module): a data generator, trained with the WGAN-GP method.
        device (str): device used for torch.
    Returns:
        models (dict, (training_method, (ratio, model))): dictionnary with models."""
    
    num_real_frauds = (y_train == 1).sum()
    num_normals = (y_train == 0).sum()
    max_fake_frauds = num_normals - num_real_frauds

    models = {
        "gan" : {},
        "wgan" : {}
    }

    for ratio in ratios:
        print(f"Training with ratio: {ratio}.")
        
        if ratio == 0.0: 
            # baseline
            print("No synthetic data.")

            classifier = model_class()
            classifier.fit(X_train, y_train)
            models["gan"][ratio] = classifier
            models["wgan"][ratio] = classifier

            
        else:
            num_fake_frauds = int(max_fake_frauds * ratio)
            print(f"{num_fake_frauds} frauds are generated.")

            for method in models:

                if method == "gan":
                    fake_frauds_np = generate_fake_frauds(G_gan, num_fake_frauds, latent_dim=100, device=device)
                else:
                    fake_frauds_np = generate_fake_frauds(G_wgan, num_fake_frauds, latent_dim=100, device=device)
                
                fake_frauds_df = pd.DataFrame(fake_frauds_np, columns=X_train.columns)
                y_fake = pd.Series([1] * num_fake_frauds)
                
                X_train_aug = pd.concat([X_train, fake_frauds_df], ignore_index=True)
                y_train_aug = pd.concat([y_train, y_fake], ignore_index=True)

                classifier = model_class()
                classifier.fit(X_train_aug, y_train_aug)
                models[method][ratio] = classifier

    return models