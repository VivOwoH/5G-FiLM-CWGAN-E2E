# 5G-FiLM-CWGAN-E2E

End-to-end (E2E) learning over 5G NR-like OFDM links using a Conditional Wasserstein GAN (CWGAN) as a differentiable channel surrogate. The transmitter is a FiLM-conditioned neural mapper and the receiver is a FiLM-conditioned neural receiver. Both support multiple modulations (QPSK/16-QAM/64-QAM). Simulations use 3GPP TDL/CDL channels in Sionna.

## Structure

All work is in `film-cwgan-e2e/`:

| Notebook | Purpose |
|---|---|
| `FiLM-nnrx-64qam-cwgan-real*.ipynb` | Original FiLM mapper + neural receiver + CWGAN E2E pipeline |
| `CWGAN_shot_loop.ipynb` | Shot-based hardware-adaptation loop |
| `CWGAN_benchmarks_variants*.ipynb` | Multi-modulation receiver conditioning benchmark (bit-mask, S-BN, Var-IO, FiLM) |
| `new_GAN_test.ipynb`, `CWGAN_decomp_*_torch.ipynb` | Decomposed surrogate (`y = h⊙x + r`) and link tests |
| `CWGAN_conditioning_*_torch.ipynb` | Surrogate conditioning studies (concat / FiLM / SPADE, pilot-residual map) |

Other folders and files:
- `losses/`: saved training histories (`.npz`, `.pkl`)
- `eval_result/`: evaluation outputs per experiment
- `plots/`, `figs/` and the top-level `.pdf`/`.png` files: figures
- `*_cov_mat*.npy`: channel covariance matrices used for LMMSE estimation

Notebooks ending in `_torch` use PyTorch. The others use TensorFlow. Both use Sionna.
