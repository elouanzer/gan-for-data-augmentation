import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import torch

from src.gan import Generator
from src.data import load_and_split, get_gan_training_data, scale_features, generate_fake_frauds
from src.metrics import evaluate_distributions, evaluate_correlations


def main():
    parser = argparse.ArgumentParser(description="Evaluation")
    parser.add_argument('--model_path', type=str, required=True, help='Model path .pt')
    parser.add_argument('--latent_dim', type=int, default=100, help='Latent dimension')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    
    X_train, X_test, y_train, _ = load_and_split("data/creditcard_raw.csv")
    X_train, _ = scale_features(X_train, X_test)
    X_train = get_gan_training_data(X_train, y_train)
    real_frauds_np = X_train.values
    num_features = real_frauds_np.shape[1]

    G = Generator(latent_dim=args.latent_dim, output_dim=num_features, hidden_dims=[64, 128, 256, 512]).to(device)
    G.load_state_dict(torch.load(args.model_path, map_location=device))
    print(f"Model loaded from {args.model_path}")
    
    num_frauds = real_frauds_np.shape[0]
    fake_frauds_np = generate_fake_frauds(G, num_frauds, args.latent_dim, device)
    
    print("--- RESULTS ---")
    
    avg_ks, _ = evaluate_distributions(real_frauds_np, fake_frauds_np)
    print(f"KS Average Score (0 = Perfect, 1 = Worst): {avg_ks:.4f}")
    
    corr_error = evaluate_correlations(real_frauds_np, fake_frauds_np)
    print(f"Mean Correlation Error (0 = Perfect, 2 = Worst): {corr_error:.4f}")
    
    if avg_ks < 0.2 and corr_error < 0.2:
        print("The generator is excellent. The data is ready for the data augmentation.")
    elif avg_ks > 0.5 or corr_error > 0.5:
        print("Maybe collapse mode. The generator did not learn the distribution well.")
    else:
        print("The generator is decent. It needs to be tested in the final classifier.")

if __name__ == "__main__":
    main()