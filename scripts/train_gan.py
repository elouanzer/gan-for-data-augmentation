import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset

from src.gan import Generator, Discriminator, compute_gradient_penalty
from src.data import load_and_split, get_gan_training_data, scale_features

def parse_args():
    parser = argparse.ArgumentParser(description="Training GAN")
    parser.add_argument('--method', type=str, choices=['classic', 'wgan-gp'], default='classic', help='GAN method for training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--latent_dim', type=int, default=100, help='Latent dimension')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--lambda_gp', type=float, default=10.0, help='Regularization factor for Gradient Penalty (WGAN-GP only)')
    parser.add_argument("--debug_overfit", action="store_true", help="Test the pipeline by overfitting a single batch")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | Method : {args.method}")

    # dataset
    X_train, X_test, y_train, _ = load_and_split("data/creditcard_raw.csv")
    num_features = X_train.shape[1]
    X_train, _ = scale_features(X_train, X_test)
    X_train = get_gan_training_data(X_train, y_train)
    X_train = torch.tensor(X_train.values, dtype=torch.float32)
    dataset = TensorDataset(X_train)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    if args.debug_overfit:
        print("DEBUG MODE: Overfitting on a single batch...")
        single_batch = next(iter(dataloader))
        dataloader = [single_batch] * len(dataloader)

    # model
    is_wgan = (args.method == 'wgan-gp')
    hidden_dims = [64, 128, 256, 512]
    G = Generator(latent_dim=args.latent_dim, output_dim=num_features, hidden_dims=hidden_dims).to(device)
    D = Discriminator(input_dim=num_features, hidden_dims=hidden_dims[::-1], is_wgan=is_wgan).to(device)
    
    if is_wgan:
        opt_G = optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.9))
        opt_D = optim.Adam(D.parameters(), lr=args.lr, betas=(0.0, 0.9))
    else:
        opt_G = optim.Adam(G.parameters(), lr=args.lr)
        opt_D = optim.Adam(D.parameters(), lr=args.lr)
        criterion = nn.BCELoss()

    # training
    for epoch in range(args.epochs):
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{args.epochs}]")
        for (real,) in pbar:
            real = real.to(device)
            cur_batch_size = real.shape[0]

            # D training -> for WGAN-GP, need to be more trained
            n_critic = 5 if is_wgan else 1
            
            for _ in range(n_critic):
                z = torch.randn(cur_batch_size, args.latent_dim).to(device)
                fake = G(z)
                
                real_pred = D(real)
                fake_pred = D(fake.detach())
                
                if is_wgan:
                    gp = compute_gradient_penalty(D, real, fake.detach(), device)
                    loss_D = -(torch.mean(real_pred) - torch.mean(fake_pred)) + args.lambda_gp * gp
                else:
                    loss_D_real = criterion(real_pred, torch.ones_like(real_pred))
                    loss_D_fake = criterion(fake_pred, torch.zeros_like(fake_pred))
                    loss_D = (loss_D_real + loss_D_fake) / 2
                
                opt_D.zero_grad()
                loss_D.backward()
                opt_D.step()

            # G training
            z = torch.randn(cur_batch_size, args.latent_dim).to(device)
            fake = G(z)
            fake_pred = D(fake)
            
            if is_wgan:
                loss_G = -torch.mean(fake_pred)
            else:
                loss_G = criterion(fake_pred, torch.ones_like(fake_pred))
                
            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()
            
            pbar.set_postfix({
                'Loss_D': f"{loss_D.item():.4f}", 
                'Loss_G': f"{loss_G.item():.4f}"
            })
    
    if not args.debug_overfit:
        os.makedirs("models", exist_ok=True)
        model_path = f"models/generator_{args.method}.pt"
        torch.save(G.state_dict(), model_path)
        print(f"Generator saved at {model_path}.")

if __name__ == "__main__":
    main()