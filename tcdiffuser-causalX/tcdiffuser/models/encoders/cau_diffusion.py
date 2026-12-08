import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
class GraphDenoiseModel(nn.Module):
    """Predict graph-diffusion noise from graph, node, and prior features."""
    def __init__(self, node_dim_all, Timestep, embed_dim, node_dim): #
        super().__init__()
        input_dim = node_dim_all * node_dim_all + embed_dim * node_dim_all + node_dim * node_dim + 1  # G_t + node_embed + prior + t

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, node_dim_all * node_dim_all)
        )

    def forward(self, G_t, t, node_embeddings, G_prior):
        B, N, _ = G_t.shape
        x_flat = G_t.view(B, -1)
        cond_flat = node_embeddings.view(B, -1)
        prior_flat = G_prior.reshape(1, -1).repeat(B, 1)  #B,196
        t_embed = t.float().view(B, 1) / 1000

        x = torch.cat([x_flat, cond_flat, prior_flat.cuda(), t_embed], dim=1)
        if x.size(1)!=19909:
            print(1)
        out = self.net(x)
        return torch.tanh(out).view(B, N, N)


def q_sample(G_0, t, alphas_bar, noise=None):
    """Sample a noisy graph from the forward diffusion process."""
    if noise is None:
        noise = torch.randn_like(G_0)
    sqrt_alpha_bar = alphas_bar[t].sqrt().view(-1, 1, 1)
    sqrt_one_minus_alpha_bar = (1 - alphas_bar[t]).sqrt().view(-1, 1, 1)
    return sqrt_alpha_bar * G_0 + sqrt_one_minus_alpha_bar * noise, noise

class CauDiffusion(nn.Module):
    """Conditional diffusion model that refines attention-derived causal graphs."""
    def __init__(self, node_num, his_len, embed_dim):
        super().__init__()
        self.Timestep = 1000
        self.graph_denoise_model = GraphDenoiseModel(node_num*his_len, self.Timestep, embed_dim, node_num).cuda()
        self.node_num = node_num
        self.his_len = his_len

    # def forward(self, ei, attn, batch_size):
    #     G_0 = self.build_graph_from_attention(attn, ei, batch_size, self.node_num*self.his_len)  # B, 14*8, 14*8
    #     B, N, Timestep = batch_size, self.node_num*self.his_len, self.Timestep  # Batch size, Node count, Diffusion steps
    #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #
    #     beta_start, beta_end = 1e-4, 0.02
    #     betas = torch.linspace(beta_start, beta_end, Timestep).to(device)
    #     alphas = 1.0 - betas
    #     alphas_bar = torch.cumprod(alphas, dim=0)
    #
    #
    #     # self.graph_denoise_model.train()
    #     t = torch.randint(0, Timestep, (B,), device=device)
    #     G_t, noise = q_sample(G_0, t, alphas_bar)
    #     pred_noise = self.graph_denoise_model(G_t, t)
    #     loss = F.mse_loss(pred_noise, noise)
    #     G_hat_0 = self.denoise_back(G_t, pred_noise, t, alphas_bar)
    #     # optimizer.zero_grad()
    #     # loss.backward()
    #     # optimizer.step()
    #
    #     print("Denoising Loss:", loss.item())
    #

    def forward(self, ei, attn, batch_size, node_embeddings, G_prior):
        """Optimize one noise-prediction step using GAT attention as the graph target."""

        G_0 = self.build_graph_from_attention(attn, ei, batch_size, self.node_num * self.his_len)  # [B, N=112, N]
        B, N, Timestep = batch_size, self.node_num * self.his_len, self.Timestep
        device = G_0.device

        beta_start, beta_end = 1e-4, 0.02
        betas = torch.linspace(beta_start, beta_end, Timestep).to(device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        G_0 = G_0 * (1 - torch.eye(N, device=device))

        if self.training:
            # print("yes2")
            t = torch.randint(0, Timestep, (B,), device=device)
            G_t, noise = q_sample(G_0, t, alphas_bar)

            # node_embeddings: [B, N, D]
            # G_prior: [14, 14]
            pred_noise = self.graph_denoise_model(G_t, t, node_embeddings, G_prior=G_prior)
            loss = F.mse_loss(pred_noise, noise)

            G_hat_0 = self.denoise_back(G_t, pred_noise, t, alphas_bar)

            G_hat_0 = torch.clamp(G_hat_0, 0.0, 1.0)

            # print("Denoising Loss:", loss.item())
            return G_hat_0, loss
        else:
            G_hat_0 = self.sample_graph_ddim(
                model=self,
                node_embeddings=node_embeddings,
                G_prior=G_prior,
                G_0_init=G_0,  # optional
                use_g0_as_init=True,  # or False if you want from pure noise
                Timestep=1000,
                num_ddim_steps=50
            )

            # G_hat_0 = self.sample_graph(
            #     node_embeddings=node_embeddings,
            #     G_prior=G_prior,  # [14,14]
            # )
            return G_hat_0, None







    @torch.no_grad()
    def sample_graph(
            self,
            node_embeddings,  # [B, N, D]
            G_prior,  # [14, 14]
            G_0_init=None,
            use_g0_as_init=True,
    ):
        B, N, D = node_embeddings.shape
        Timestep = self.Timestep
        device = node_embeddings.device

        beta_start, beta_end = 1e-4, 0.02
        betas = torch.linspace(beta_start, beta_end, Timestep).to(device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        if use_g0_as_init and G_0_init is not None:
            noise = torch.randn_like(G_0_init)
            G_t = alphas_bar[-1].sqrt() * G_0_init + (1 - alphas_bar[-1]).sqrt() * noise
        else:
            G_t = torch.randn(B, N, N, device=device)

        T = N // G_prior.shape[0]
        # G_prior = G_prior.repeat(T, T).to(device)

        for t_step in reversed(range(Timestep)):
            t_tensor = torch.full((B,), t_step, device=device, dtype=torch.long)

            pred_noise = self.graph_denoise_model(
                G_t, t_tensor, node_embeddings, G_prior
            )

            alpha = alphas[t_step]
            alpha_bar = alphas_bar[t_step]
            sqrt_alpha = alpha.sqrt()
            sqrt_one_minus_alpha_bar = (1 - alpha_bar).sqrt()

            G_t = (G_t - sqrt_one_minus_alpha_bar * pred_noise) / sqrt_alpha

            G_t = torch.clamp(G_t, 0.0, 1.0)

        return G_t



    @torch.no_grad()
    def sample_graph_ddim(self,
            model,
            node_embeddings,  # [B, N, D]
            G_prior,  # [14, 14]
            G_0_init=None,  # Optional [B, N, N]
            use_g0_as_init=True,
            Timestep=1000,
            num_ddim_steps=50
    ):
        B, N, D = node_embeddings.shape
        device = node_embeddings.device

        beta_start, beta_end = 1e-4, 0.02
        betas = torch.linspace(beta_start, beta_end, Timestep).to(device)
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)  # [T]
        sqrt_alpha_bar = alphas_bar.sqrt()
        sqrt_one_minus_alpha_bar = (1 - alphas_bar).sqrt()

        ddim_steps = np.linspace(Timestep - 1, 0, num_ddim_steps, dtype=int)

        if use_g0_as_init and G_0_init is not None:
            noise = torch.randn_like(G_0_init)
            G_t = sqrt_alpha_bar[-1] * G_0_init + sqrt_one_minus_alpha_bar[-1] * noise
        else:
            G_t = torch.randn(B, N, N, device=device)

        T = N // G_prior.shape[0]
        # G_prior_exp = G_prior.repeat(T, T).to(device)

        for t_idx in range(len(ddim_steps)):
            t = ddim_steps[t_idx]
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

            pred_noise = model.graph_denoise_model(
                G_t, t_tensor, node_embeddings, G_prior
            )

            alpha_bar_t = alphas_bar[t]
            sqrt_alpha_bar_t = alpha_bar_t.sqrt()
            sqrt_one_minus_alpha_bar_t = (1 - alpha_bar_t).sqrt()

            G_0_pred = (G_t - sqrt_one_minus_alpha_bar_t * pred_noise) / sqrt_alpha_bar_t

            if t_idx < len(ddim_steps) - 1:
                t_next = ddim_steps[t_idx + 1]
                alpha_bar_next = alphas_bar[t_next]
                G_t = alpha_bar_next.sqrt() * G_0_pred + (1 - alpha_bar_next).sqrt() * pred_noise
            else:
                G_t = G_0_pred

            G_t = torch.clamp(G_t, 0.0, 1.0)

        return G_t

    def build_graph_from_attention(self, attn, edge_index, batch_size, num_nodes_per_graph):
        G = torch.zeros(batch_size, num_nodes_per_graph, num_nodes_per_graph, device=attn.device)

        batch_id = torch.div(edge_index[0], num_nodes_per_graph, rounding_mode='trunc')  # [E]
        src = edge_index[0] % num_nodes_per_graph  # [E]
        dst = edge_index[1] % num_nodes_per_graph

        for b in range(batch_size):
            mask = (batch_id == b)
            s = src[mask]  # source node indices in this batch
            d = dst[mask]  # destination node indices
            a = attn[mask].squeeze()  # [E_b]
            G[b, s, d] = a

        return G  # shape: [B, N, N]

    def denoise_back(self, G_t, pred_noise, t, alphas_bar):
        sqrt_alpha_bar = alphas_bar[t].sqrt().unsqueeze(1).unsqueeze(2)  # [B, 1, 1]
        sqrt_one_minus_alpha_bar = (1 - alphas_bar[t]).sqrt().unsqueeze(1).unsqueeze(2)

        G_hat_0 = (G_t - sqrt_one_minus_alpha_bar * pred_noise) / sqrt_alpha_bar
        G_hat_0 = torch.clamp(G_hat_0, min=0.0, max=1.0)
        return G_hat_0





