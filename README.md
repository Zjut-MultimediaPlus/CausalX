# CausalX

CausalX is a causal-representation learning framework for multimodal forecasting. It constructs a time-unrolled causal graph from target variables, gridded observations, and environmental covariates, then uses the graph representation and causal supervision to improve the host forecasting model.

The associated paper has been published at ICML 2026. **Paper:** [ICML 2026 virtual poster](https://icml.cc/virtual/2026/poster/61373).

## CausalX on TC-Diffuser

This repository demonstrates CausalX by integrating it into [TC-Diffuser](https://github.com/lin-lab/TC-Diffuser), a tropical-cyclone forecasting baseline. TC-Diffuser's trajectory-diffusion pipeline is retained, while CausalX contributes a causal graph branch and auxiliary training objectives.

### CausalX additions in this example

- `tcdiffuser/models/encoders/cau_tc_diffuser.py`: multimodal graph encoding and causal supervision based on time-delayed mutual information (TDMI), VAE reconstruction, and node interventions.
- `tcdiffuser/models/encoders/cau_diffusion.py`: conditional diffusion refinement of the attention-derived causal graph.
- `tcdiffuser/models/encoders/mgcvae.py`: construction of causal inputs, fusion of the graph representation with the baseline representation, and propagation of the auxiliary losses.
- `models/autoencoder.py`, `models/trajectron.py`, and `tc_diffuser.py`: return, aggregate, log, and optimize the CausalX losses together with the original diffusion loss.

## Requirements

- Python 3.8.8
- PyTorch 1.11.0 with CUDA
- The TC-Diffuser baseline dependencies
- Additional CausalX dependencies:

```bash
pip install torch-geometric statsmodels scikit-learn openpyxl
```

CausalX creates CUDA modules directly, so a CUDA-capable GPU is required by the current implementation.

## Data and checkpoint preparation

Download the original TC-Diffuser artifacts:

- [Processed datasets](https://pan.baidu.com/s/1b-6QAht46iqJTlo0-VAozA?pwd=TCDI)
- [Checkpoint](https://pan.baidu.com/s/1D7YZCfRRlxYF8SWesyv0Kw?pwd=TCDI)

Then:

1. Place the processed dataset directory under `tcdiffuser/` and set `data_dir` in `tcdiffuser/configs/baseline.yaml` to the local processed-data directory.
2. Place the checkpoint under `tcdiffuser/experiment/` if evaluation from a checkpoint is required.
3. Keep `prior_tc_diffuser_no_id.xlsx` in `tcdiffuser/`; it supplies the prior causal graph used by CausalX. The code resolves this file relative to the project directory.

## Training and evaluation

Set `eval_mode: false` in `tcdiffuser/configs/baseline.yaml` to train, or `eval_mode: true` to evaluate.

```bash
cd tcdiffuser
python main.py
```

## Adapting CausalX to another forecasting model

The implementation is deliberately separated into a reusable causal branch. To adapt it to another model, follow this integration pattern:

1. **Define graph variables.** Convert the model history into target-variable sequences, gridded observations, and environmental covariate embeddings. In this repository, this happens in `MultimodalGenerativeCVAE.obtain_encoded_tensors`.
2. **Instantiate the causal module.** Import `CauModule` and set `node_num` to the number of variables per timestep and `his_len` to the history length. These values must match the tensors supplied to the module.
3. **Build the causal representation.** Call `CauModule(all_modal, image_obs, node_num)`. It returns `graph_repr` and the auxiliary TDMI, VAE, intervention, and causal-diffusion losses.
4. **Fuse representations.** Pass `graph_repr` to the host model's fusion layer alongside its original encoded features. Here, `TransformerFusionModel` fuses the baseline trajectory encoding, gridded-field encoding, and causal graph encoding.
5. **Include auxiliary losses in training.** Propagate the returned losses through the host model and add them to the original task loss. The current trainer uses:

```python
loss = task_loss + loss_tdmi + loss_granger + 0.5 * loss_vae + loss_calculus + loss_cau_diffusion
```

6. **Provide a prior graph.** The causal diffusion branch expects a square prior matrix compatible with the time-unrolled graph size: `(his_len * node_num, his_len * node_num)`.

The optional `compute_granger_matrix` utility is included for experimentation but is not part of the active loss in this release.

## Implementation notes

`main.py` currently sets `CUDA_LAUNCH_BLOCKING=1`, which is useful for debugging CUDA errors but may slow execution. The training loop also writes per-epoch loss tuples under `loss_res/`; create that directory before training if it does not already exist.
