import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def load_and_split(filepath, target_col='Class', test_size=0.2, random_state=1234):
    """
    Load data and split it.
    
    Args:
        filepath (str): path to the file.
        target_col (str): column name of the target.
        test_size (float, between 0 and 1): proportion of the test data.
        random_state (int): set one for experiment reproduction.
    Returns:
        X_train (pd.DataFrame): X for train.
        X_test (pd.DataFrame): X for test.
        y_train (pd.Series): y for train.
        y_test (pd.Series): y for test.
    """
    df = pd.read_csv(filepath)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=y, # to keep a good proportion of y in the test
        random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test

def scale_features(X_train, X_test, scaler_type="standard"):
    """
    Standardize the data to facilitate training convergence.
    
    Args:
        X_train (pd.DataFrame): X for train.
        X_test (pd.DataFrame): X for test.
        scaler_type (str, "standard" or "minmax"): the scaling method to use.
    Returns:
        X_train_scaled (pd.DataFrame): scaled X for train.
        X_test_scaled (pd.DataFrame): scaled X for test.
    """
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    return X_train_scaled, X_test_scaled

def get_gan_training_data(X_train_scaled, y_train):
    """
    Isolate only frauds for GAN training.
    
    Args:
        X_train_scaled (pd.DataFrame): scaled X for train.
        y_train (pd.Series): y for train.
    Returns:
        X_train_frauds (pd.DataFrame): scaled X for train having only frauds.
    """
    X_train_reset = X_train_scaled.copy()
    y_train_reset = y_train.reset_index(drop=True)
    X_train_frauds = X_train_reset[y_train_reset == 1]
    return X_train_frauds

def generate_fake_frauds(generator, num_samples, latent_dim, device):
    """
    Generates synthetic fraud samples using the trained GAN generator.

    Args:
        generator (Generator): trained Generator model.
        num_samples (int): number of synthetic frauds to generate.
        latent_dim (int): latent dimension.
        device (str): device used for torch.

    Returns:
        fake_frauds (np.ndarray, (num_samples, num_features)): array containing the synthetic frauds.
    """
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(device)
        fake_frauds = generator(z).cpu().numpy()
    return fake_frauds