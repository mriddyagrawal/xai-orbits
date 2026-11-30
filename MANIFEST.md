# Manifest of files kept out of git

`data/` and `checkpoints/` are gitignored. This file records the SHA-256 hash and
size of every file in them at the time the committed results were produced.
Regenerate with `scripts/update_manifest.py`. See `REPRODUCE.md` for the commands
that recreate the files. Hashes may differ on another machine: the ODE integrator
and the training loop are deterministic for a fixed platform and library build,
not across them.

## Datasets

| File | Bytes | SHA-256 |
|------|------:|---------|
| `data/in_range_test/config.json` | 554 | `9f2f7344f5020caa459b1c7f6b7f55ab2a822868aa2cd27ee3cd10a65ca4e851` |
| `data/in_range_test/params.csv` | 153573 | `37ff77f8adaadb2d1dab053ea069e8d24e3d9afa08ce51d9cf330959d99aa117` |
| `data/in_range_test/trajectories.npy` | 800128 | `9f6a40fb55d9cfcaa12a3980e7ddb05d38cd00e010a54b832a670d872a88a67d` |
| `data/in_range_test/velocities.npy` | 800128 | `efe46de238361020d40ddab833c1c46b44fa39cca750e2fa6275f882d57600a6` |
| `data/ood_ecc/config.json` | 548 | `f3a988e4d3dc60e6249963defc468173c0fe4c223abaada7c2a6c00877f96c57` |
| `data/ood_ecc/params.csv` | 153830 | `5e8e7b009977607180d25fe16cb012c11a77068906d1b75694d3fb1b59a37927` |
| `data/ood_ecc/trajectories.npy` | 800128 | `3ad96ef1ff357ed1959746d392f3fe68be59e2439fedb03d492fbd26f4ab968f` |
| `data/ood_ecc/velocities.npy` | 800128 | `8ae3e19e12e64a9c1b6e1e901df62097f20bf139629b2359e07dd76d2152e008` |
| `data/ood_tight/config.json` | 562 | `33585ac5e5dd1b57e48b110f495e5817111afd118ce324daff67e67b0d1f99ef` |
| `data/ood_tight/params.csv` | 155978 | `723fd9f45c4347bfa9298b81385948b945831aedd5c743e68699e8abcb476fc6` |
| `data/ood_tight/trajectories.npy` | 800128 | `6566d187e53c8ec97f6f40e1b6e27d13e3d948b20dfd60d2fc3cc1b3b1c4d435` |
| `data/ood_tight/velocities.npy` | 800128 | `1ec625b989df8f31f533f59a1a7d9aa97ce9e7f7a9779ebb56e533b775120a1e` |
| `data/ood_wide/config.json` | 554 | `ca9b5ce7774460840b3fa033f07950922fae1bc170fe56f8985d4f653b8cdbd6` |
| `data/ood_wide/params.csv` | 152041 | `74a66a8602c18f8db4767727894f39f925f1237954d4fe9cca148c84ad8fc47d` |
| `data/ood_wide/trajectories.npy` | 800128 | `076b8ccb0e8d1200a1fec66b86efa3573cc5e25de7adeef7cb43c26f48d072a7` |
| `data/ood_wide/velocities.npy` | 800128 | `9855eba31bec0ddf736241b0ecad735c904efcef271a675da8bbf57449e87dc0` |
| `data/train/__pycache__/orbital_params_chunk_000000.cpython-311.pyc` | 2261364 | `34a854f16e6715ebedb1176d6d397c555d061fce88906750c0ece52be78990d0` |
| `data/train/__pycache__/orbital_params_chunk_000001.cpython-311.pyc` | 2261386 | `91217bd08f39ac56377cd3c243f6f13db5284a7297808ae916fed5add0aecf45` |
| `data/train/config.json` | 415 | `46e2735b86ac1c82e675450b5e6f0ed18730da0bb537a1f9d8e6e834d2ce881b` |
| `data/train/euler_error_chunk_000000.pt` | 2144 | `6ad39381dba34773e9feb797ed6b1b28c3750a30544fa1d39b78ef8ee8e178d4` |
| `data/train/euler_error_chunk_000001.pt` | 2144 | `645b00cf9060bcc36381428ba8167cde975a6944c642f0c06804994b5c8fc703` |
| `data/train/metadata.pt` | 1459 | `ffea91b40b08ac23d58e1728184849e63e8e8f0d029af17333030287e7a1c7be` |
| `data/train/orbital_params_chunk_000000.py` | 2625295 | `698354e69e5c35ca830a453732c77c7c352e9b5fdfb290f22e21aa0d522db361` |
| `data/train/orbital_params_chunk_000001.py` | 2625269 | `eb572adb6f8d98b4eca008ed4138ff675b5b5b9604ec4be805316a3679d489aa` |
| `data/train/trajectories_chunk_000000.pt` | 8001767 | `d0bf0000cc30c6a020bd1962da5ea56a0754620c68d2de31fb1afaaf0a01138c` |
| `data/train/trajectories_chunk_000001.pt` | 8001767 | `f1898052ef5d70863bfcc56d7f8e524163b0e1680e224b32fb43ca95ef78cce6` |

## Checkpoints

_None yet._

## Readout tables

_None yet._
