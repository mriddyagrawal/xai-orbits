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
| `data/.DS_Store` | 6148 | `6a9a75f075e1b24b9dafe9b149c74791574e46e2089c8c8c58bf88f5ca1af0c0` |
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

| File | Bytes | SHA-256 |
|------|------:|---------|
| `checkpoints/ctx100_rand1.pt` | 206915 | `6400d654a5b0b65f0f68173c90ff7c772f79aca2335872c4c759f531acfd0e07` |
| `checkpoints/ctx100_rand2.pt` | 206915 | `7b46ddc552918b6e71bf13585790ee56b4af8872a61b93494451919d9e7f1bc1` |
| `checkpoints/ctx100_rand3.pt` | 206915 | `448b12b01ac7069f090a0afada8481afa36bea2f65b8c6c497466e71ee166618` |
| `checkpoints/ctx100_seed1.pt` | 206915 | `459a866b05fbc294f2e22678cb99edd7dc185a2ea97452baa36269bc3fb6ab26` |
| `checkpoints/ctx100_seed2.pt` | 206915 | `3d132369cb338b6b847aab72624bd3e125dcec3ef0d3ba260d58c7303a53acde` |
| `checkpoints/ctx100_seed3.pt` | 206915 | `4951e8579ef91f9e8c0765d523051cc8fdf7f421cf05346a7c6ce5e7266eb198` |
| `checkpoints/ctx2_rand1.pt` | 114293 | `2fbdc99f5f48fff430a2c82a70a5d73d6f2889db820401d33df28ade6a2d3c6b` |
| `checkpoints/ctx2_rand2.pt` | 114293 | `0b2f50033c98f556eeb5fac150a05a0ea7384acc1a3091d6d7c0db9ad6cd0baa` |
| `checkpoints/ctx2_rand3.pt` | 114293 | `b07033eee97990caa15be041899fece9498b46b25a1d50afb938662de12cc501` |
| `checkpoints/ctx2_seed1.pt` | 114293 | `440f5e799d98df0cb0145f786c8dfebbecfaa3fa62e7a89813e7bfbb69426c09` |
| `checkpoints/ctx2_seed1_nf.pt` | 114410 | `ef1e9d5c0553cf5fe5ab84d71770f02208163996b2af98f720c7899b499c68b3` |
| `checkpoints/ctx2_seed2.pt` | 114293 | `7732ecf59fc0b48497d5b74fcfd832ccfde19ee0a86ae7d36a10fe5de5c25925` |
| `checkpoints/ctx2_seed2_nf.pt` | 114410 | `b8dadfb3ef8a2170da9edfb7fd9a2fe7a3ae2ecbb27780d7c8669be471911a6a` |
| `checkpoints/ctx2_seed3.pt` | 114293 | `dd86b2de8f5217ff2345e38d66cc8f68732e4ebe738feb331da8420a5cb3817b` |
| `checkpoints/ctx2_seed3_nf.pt` | 114410 | `718ae7453437ec8b3524c98d5988e2b2dd01676d5df30d028d6aa37ed315cc66` |

## Readout tables

| File | Bytes | SHA-256 |
|------|------:|---------|
| `data/readout/ctx100_rand1__in_range_test.npz` | 8854038 | `1a265c5383eadbe79cd4f746040c6b86f065f36ee34f5cd4cdfdf6a262e05d6a` |
| `data/readout/ctx100_rand1__ood_ecc.npz` | 8849578 | `141684b61ed317c917a10ca81ca4bde5da51f202dfb62dd43f1b6c5acc33baf7` |
| `data/readout/ctx100_rand1__ood_tight.npz` | 8962622 | `baa1dea7db6422172eddf61186a9b4ab0a06ba558738d90c23e75baf068a06c5` |
| `data/readout/ctx100_rand1__ood_wide.npz` | 8665992 | `22235ea741dc06f30cadec9e65c3a7fd08bdb4bad7fb586cacf8c7b089ca2278` |
| `data/readout/ctx100_rand2__in_range_test.npz` | 8853425 | `ebd389298d612e04461d997a046b95de11603bdc23071a4f71b489adbb5519ed` |
| `data/readout/ctx100_rand2__ood_ecc.npz` | 8844321 | `5e529a5b795e79126269e70223248ca1f9dc03aa2110e189f6947d8c4c7fdf33` |
| `data/readout/ctx100_rand2__ood_tight.npz` | 8963628 | `e3a30b077f1870e67f4de5af0ca2add654212e754daf29fad66844c93c958a49` |
| `data/readout/ctx100_rand2__ood_wide.npz` | 8660443 | `4ac1b51347bfca3078cd4d5063c2548384b2b70404afe3761e70220235e0170b` |
| `data/readout/ctx100_rand3__in_range_test.npz` | 8850489 | `1ca0b72be612b812cf4ba9e64d205347f3bf98368cb257a8b7a1427fd2500a9c` |
| `data/readout/ctx100_rand3__ood_ecc.npz` | 8843451 | `da6b8e0a37eed270befc16513c8454b26f2ca478a622df3f3b93f1cc6b2e697a` |
| `data/readout/ctx100_rand3__ood_tight.npz` | 8965589 | `d96401988a8171ecea33542f7ccc38ed56e7dbff4a30d76d9ba00a211c36b4b4` |
| `data/readout/ctx100_rand3__ood_wide.npz` | 8666994 | `2922b0a3a8a751ab99cc7054df8ad38f107e61247870d4a63f6009bd5cb734d5` |
| `data/readout/ctx100_seed1__in_range_test.npz` | 8653454 | `c684917d42ed9e59b6cc2f997cea21b652812f3025865e6f71ed17b9be2f0063` |
| `data/readout/ctx100_seed1__ood_ecc.npz` | 8664270 | `be2e66a580d31d52289101ea2f9b6457089468d1cc14b8e0a16285b0eada99c0` |
| `data/readout/ctx100_seed1__ood_tight.npz` | 8908586 | `e5619de218facfecf12fd237148f92ed3664c53c83cb56e9e0f0f9c4cc4928ac` |
| `data/readout/ctx100_seed1__ood_wide.npz` | 8485072 | `6570b2a11cc80b52c0655c7021e2bb6a836587563630e052820cbdc951572d79` |
| `data/readout/ctx100_seed2__in_range_test.npz` | 8652790 | `caa59edfd5596596a0b2a22c571deb6b9b0d20b0ac5c9147e193a5d6a7572a50` |
| `data/readout/ctx100_seed2__ood_ecc.npz` | 8663150 | `0791af6fe177719b249424c290b4153b3ce3a479c2c375c76b5139abcfb20b03` |
| `data/readout/ctx100_seed2__ood_tight.npz` | 8916192 | `081471812875396aca73a53c03accc950ee20481fae74e41a4a78289ead0df5b` |
| `data/readout/ctx100_seed2__ood_wide.npz` | 8479733 | `f61639a1a8dc6db80244660d28bbf922cdca54504e27afe971b91d41bbf141c9` |
| `data/readout/ctx100_seed3__in_range_test.npz` | 8654508 | `7292afc9b0cc56b097ae26b13dd243797ac617d3c4ad1c28a2bf6d5f83360f69` |
| `data/readout/ctx100_seed3__ood_ecc.npz` | 8661863 | `9c3ac49804b41b2709ca9ad989ac33d4109b191b5839d2b7b0ff1265fdef720e` |
| `data/readout/ctx100_seed3__ood_tight.npz` | 8915494 | `406846a5bd2d5dc5b79284587dfec0fb132f56b1a44e460187a6eba12b2fe97a` |
| `data/readout/ctx100_seed3__ood_wide.npz` | 8478563 | `401349ef977622d06179c4307affa050cf871ed86856ce5ff3097f2479dfea0c` |
| `data/readout/ctx2_rand1__in_range_test.npz` | 8820349 | `85f06fde044f28221b1835dc594b938bce97fa07ccc680cadd78396362aca6e8` |
| `data/readout/ctx2_rand1__ood_ecc.npz` | 8805276 | `2c151602115a4d641063c8dd732ebe011874829a0d06ee87d1b144324cc08d10` |
| `data/readout/ctx2_rand1__ood_tight.npz` | 8928467 | `fd9925be54f8c1bd96b282994ae433366f64d38d1a7fbd0b8777e9fe378961fe` |
| `data/readout/ctx2_rand1__ood_wide.npz` | 8630536 | `0e404f1899cf7f95e268bb389f8f9d32436cf5b8a25923af2b259a9b1cf4d913` |
| `data/readout/ctx2_rand2__in_range_test.npz` | 8820525 | `0936c1b327a72e79e62f3459633482ad4c3d67a73496ad07f4a690d7d41d2ede` |
| `data/readout/ctx2_rand2__ood_ecc.npz` | 8812821 | `ebb13f70feb1a8cc288df56226086dbbf2030974a62948068f4fbfcbb2f2bd82` |
| `data/readout/ctx2_rand2__ood_tight.npz` | 8882142 | `00851b880ab32d718754cbf7a99f79a4ef4ae8be34e24a5d8e51d849f6180db6` |
| `data/readout/ctx2_rand2__ood_wide.npz` | 8657733 | `7f40e7437849f505e7a248172adade5ea37253ff2c307ba2a73d2c53418b74ec` |
| `data/readout/ctx2_rand3__in_range_test.npz` | 8847954 | `83173a81cc3faac6e787b48b9acd4edf7accdaca7273e6513ede4dfe4d35311c` |
| `data/readout/ctx2_rand3__ood_ecc.npz` | 8830541 | `14a02aa02461fb8db58d1d84a967f04b2df831e832ce35f0b2aca76541f049ab` |
| `data/readout/ctx2_rand3__ood_tight.npz` | 8889846 | `f6a01d8a0398d77c5378f6fb5363a58cdbe5679b102aafdef958b6b7f4bf0db9` |
| `data/readout/ctx2_rand3__ood_wide.npz` | 8662906 | `9259833dd036a88470840afa70e2632f88ee32c7bb4c96693b34583fcba16abf` |
| `data/readout/ctx2_seed1__in_range_test.npz` | 8678627 | `b6ddb19c15bec6565fd57589cd8fc2690a1ed6e71ba017d1310f64f38d710ebd` |
| `data/readout/ctx2_seed1__ood_ecc.npz` | 8679427 | `0b3055a686246b88a0c8455a67aea1ad6cb985c4550c81ecb79c3f4c19922979` |
| `data/readout/ctx2_seed1__ood_tight.npz` | 8896723 | `8d701d697d20ab9084c88233a274c0ca95a13b24874e171dd0aad01e6171890d` |
| `data/readout/ctx2_seed1__ood_wide.npz` | 8455624 | `8f1394a4e5a7d116d84cea49c78b9fcbfdf064d9791ccfb620aed6c08d054cee` |
| `data/readout/ctx2_seed1_nf__in_range_test.npz` | 8644332 | `bcb7891d1ae95f4a5ad70362966bb44cd72eaedcee624ceecdfd7ebc20f87b97` |
| `data/readout/ctx2_seed1_nf__ood_ecc.npz` | 8617655 | `ec3172c61e9f69b176252b0dfbc0cd9009ba059ca40204f4f5bafb95465ece08` |
| `data/readout/ctx2_seed1_nf__ood_tight.npz` | 8913794 | `9a867326a9634709456ac5c54f749698bce1635a3536a37651e09c8abdc0faaf` |
| `data/readout/ctx2_seed1_nf__ood_wide.npz` | 8417185 | `ac76b321abdad9db87e05cbd3ac94a7729c1c447f19b2f4a69284dd37d6a9842` |
| `data/readout/ctx2_seed2__in_range_test.npz` | 8679945 | `58d47c129d519f129f2941bc3893df0af66d916ab3ef7f3a39fabbf5e7e841b7` |
| `data/readout/ctx2_seed2__ood_ecc.npz` | 8679860 | `a4d042a6e77d1cd5115b6722e98ee28fe54a470beb94ac40c6b3368d443a49ec` |
| `data/readout/ctx2_seed2__ood_tight.npz` | 8898566 | `b6c302647be57be9e21c63c8a9a1d62e7167c1af0ee86d77f76c031340ba1adf` |
| `data/readout/ctx2_seed2__ood_wide.npz` | 8456012 | `4bd90a95ea1834813cf1b6fe448e7fb43672337e4efaa83fe788ec6ff4628cd6` |
| `data/readout/ctx2_seed2_nf__in_range_test.npz` | 8643360 | `1a019783df105ef9396f4c4e5fcb9b81056399777d6dde12396c4bbf5f70b32e` |
| `data/readout/ctx2_seed2_nf__ood_ecc.npz` | 8616052 | `ef0c6c3cd7ef8821dc9794dc0c210ce193f080fb20a2d7ebeaa1a344250f0e4f` |
| `data/readout/ctx2_seed2_nf__ood_tight.npz` | 8913305 | `76f96b4ac8a010eda729f1905ca32a6458dea8525040fe4dda19d737871b8e98` |
| `data/readout/ctx2_seed2_nf__ood_wide.npz` | 8412699 | `5517abc9268e7afc22e494d73f06fb1041195f6fb047abde02c0173900535b5e` |
| `data/readout/ctx2_seed3__in_range_test.npz` | 8679041 | `b602fd45c70f78a0584370e7586aae800a7e5d6f82e8429142aabee150194515` |
| `data/readout/ctx2_seed3__ood_ecc.npz` | 8679877 | `e6ac9360b4d32edcdb28ec904a19bcadcad37ea349fdf168a2584a3392f94577` |
| `data/readout/ctx2_seed3__ood_tight.npz` | 8896204 | `627a68ccf0fc2baa757a00f6b4b7fb0a71fb2f669c6df5899ace9b1e653296e4` |
| `data/readout/ctx2_seed3__ood_wide.npz` | 8454842 | `e36c9ab45219508505979c53084be2ddc9435fe8e7002aa1d36d8073011bb308` |
| `data/readout/ctx2_seed3_nf__in_range_test.npz` | 8643419 | `078396205cce97443c0b8a54303ebc480b6ca9c9b7944eabbfac47fc40550a9e` |
| `data/readout/ctx2_seed3_nf__ood_ecc.npz` | 8619141 | `90d0001e5c0df926daef3fc0cb8e62c37ae6a910aec9c3a36f97b139a24aaef1` |
| `data/readout/ctx2_seed3_nf__ood_tight.npz` | 8913124 | `b8eb8335ee45f02b9ace4278ce3dc80c06dac23fd6cadc7e77dfc1d95cbe8ea1` |
| `data/readout/ctx2_seed3_nf__ood_wide.npz` | 8413294 | `102764dc642ae215a72bd9ba39b9e22c05a7dea24bfa670329453bc29fdb2ad1` |
| `data/readout/noisy_ctx100_seed1__in_range_test.npz` | 9677811 | `859b46c8b7acdc577a2ab7dbfaf37c0448dc52fcc2b93d8369398fa018a9a247` |
| `data/readout/noisy_ctx100_seed1__ood_ecc.npz` | 9679958 | `7c24758bd2f073f9982a565d99bf1bea6582863437ad1b953459fc6841649e45` |
| `data/readout/noisy_ctx100_seed1__ood_tight.npz` | 9820540 | `19f7dcb828fa36e6fe0032a8d95731015edc9b5fea07a1fb908caf4b3602d0e1` |
| `data/readout/noisy_ctx100_seed1__ood_wide.npz` | 9515767 | `4418d3c1c2851bbd0d8d33bdb086ad894840db1619ed1acd9ffd7f8717dc824c` |
| `data/readout/noisy_ctx100_seed2__in_range_test.npz` | 9678214 | `ffaf2f3f05a9694fc41d80f2ae36decb2984ea86dca222d99107c40511398c20` |
| `data/readout/noisy_ctx100_seed2__ood_ecc.npz` | 9680862 | `4c9247dee736025db9a46048e47948acd6b8b73f9cb52bb4c511dc4b26bf7a86` |
| `data/readout/noisy_ctx100_seed2__ood_tight.npz` | 9819621 | `c55f6d58a7cc05c5dca2de5a74906c3c027b170dcadb38ff8d6f191a973485ad` |
| `data/readout/noisy_ctx100_seed2__ood_wide.npz` | 9515003 | `8c82cb5c5c2c39ae4a8f288c60abdb02493dfdaacc83181ec2c52a17a42af508` |
| `data/readout/noisy_ctx100_seed3__in_range_test.npz` | 9678230 | `ad622c7b8eefea91c2a4f5ba379a8c974b9743a18b74803872844511f9f01e5d` |
| `data/readout/noisy_ctx100_seed3__ood_ecc.npz` | 9681196 | `27a785ccc56c672d16ade03c3a36fced4e73184770ddfb46326833acdc498ac1` |
| `data/readout/noisy_ctx100_seed3__ood_tight.npz` | 9819809 | `37373929ab5eea0248a6fe0d270595ebd8062343c29f51ed036b9a59777fd5fc` |
| `data/readout/noisy_ctx100_seed3__ood_wide.npz` | 9515006 | `ba58d283e88a620afacfc68771269802ab22de562bc96d05bb21200882890bc5` |
| `data/readout/noisy_ctx2_seed1__in_range_test.npz` | 9687486 | `658733717aaa29c41336b3c2888e8fbe4f47ca8071e1d3dda9401dbfe905990a` |
| `data/readout/noisy_ctx2_seed1__ood_ecc.npz` | 9682042 | `2753068ac2dffe14f0857dd5747e44c6e5fece69e18af680f9010c81e5a1cdda` |
| `data/readout/noisy_ctx2_seed1__ood_tight.npz` | 9819894 | `43f9f648917edb1bcfe95a782dc7743971b1994b74c0367df66768296c771010` |
| `data/readout/noisy_ctx2_seed1__ood_wide.npz` | 9514176 | `78c29708e6902db0a64a7fa8315d11e7c12a38e802505ed1377139af1dee1ae3` |
| `data/readout/noisy_ctx2_seed1_nf__in_range_test.npz` | 9677810 | `35a675c706e02f879de71de4e3b14a7d115fd1b68ba1eb899accc8e203f7632d` |
| `data/readout/noisy_ctx2_seed1_nf__ood_ecc.npz` | 9670073 | `8913a62286a22962d02c7a3396f10d25e4449e3ca04d29ec638478a3c8764e3e` |
| `data/readout/noisy_ctx2_seed1_nf__ood_tight.npz` | 9819469 | `943419902940ebc645fc7d9a9d1d8a49ea432045dfd29664fbf4c2de5d36a838` |
| `data/readout/noisy_ctx2_seed1_nf__ood_wide.npz` | 9510950 | `adbb909f6dbae85c52395593564029aef7ff695f13807c0947c5d58840ebf443` |
| `data/readout/noisy_ctx2_seed2__in_range_test.npz` | 9687321 | `a2abef682507e5d7966f09ed3a63993bab2527662c8c3090d6c7558c884edc01` |
| `data/readout/noisy_ctx2_seed2__ood_ecc.npz` | 9682001 | `c941d92e255324a424420619fd79731941e588e707c992ef9e0e508f5ad9847d` |
| `data/readout/noisy_ctx2_seed2__ood_tight.npz` | 9820289 | `c236c55b4b386ac2b872c22dffd4bd2d8e2f16531a92361fdf866bfa68444bb0` |
| `data/readout/noisy_ctx2_seed2__ood_wide.npz` | 9514268 | `14db59b9989268417dd8ce6f76f3ef9e21f51f2611f2fe217424a1fb8ff76f9d` |
| `data/readout/noisy_ctx2_seed2_nf__in_range_test.npz` | 9677651 | `9084ef42d7ba99bb6c25fac0d938c16e73a78b4ace360f49eb9b6b76024c388a` |
| `data/readout/noisy_ctx2_seed2_nf__ood_ecc.npz` | 9670219 | `6973a482b7b5df3c2f86d699cffda9204c54d6a8de75c6c044e0277a74b722d4` |
| `data/readout/noisy_ctx2_seed2_nf__ood_tight.npz` | 9819663 | `7e622541467251a2f3e44aea68595f8859b1d4c3af5948e97e4171babc98b8cb` |
| `data/readout/noisy_ctx2_seed2_nf__ood_wide.npz` | 9510495 | `1e0eb7e44bd024b4f8ceb8378c765e0030112d1f45e89fae4d5adf6d35b993e3` |
| `data/readout/noisy_ctx2_seed3__in_range_test.npz` | 9687240 | `a608cb0baca02e297010acb7e6befdb4a07cfa1745038950a9abd3e79cd59711` |
| `data/readout/noisy_ctx2_seed3__ood_ecc.npz` | 9681993 | `314f0dd675fb816bf3b1471aed4321e5d221301b9d4b47f71b02203c78a061c7` |
| `data/readout/noisy_ctx2_seed3__ood_tight.npz` | 9820195 | `edb3801a5c7510a1767158cae678104ffb8699f5f7d757c01ed25e30921bab19` |
| `data/readout/noisy_ctx2_seed3__ood_wide.npz` | 9514042 | `196a2ff984654ebb1866f1e95a4d545f0e098d34d97ed1fb17c8d928b9bba77e` |
| `data/readout/noisy_ctx2_seed3_nf__in_range_test.npz` | 9678083 | `cafafeb78c8f1654a93894716d5726d3fff0677b5eecaa19e561553b26a84fad` |
| `data/readout/noisy_ctx2_seed3_nf__ood_ecc.npz` | 9670364 | `788af5568fe88e5edb0f952ee1efac7f0bd68823fe2cd8deb25d85df97b81982` |
| `data/readout/noisy_ctx2_seed3_nf__ood_tight.npz` | 9819631 | `df93f4f68f916187c95dc1094a7c3bae8d8251138bb39398cab6b8bb255e7d03` |
| `data/readout/noisy_ctx2_seed3_nf__ood_wide.npz` | 9510054 | `4632ab82da5acfed619f6c25ae71802b0073bc8688e2c4b0e4693eb3062df155` |
| `data/readout/truth__in_range_test.npz` | 7903857 | `a6adda809c9339db13cfbcc3dcff130dfb232e41e3dbee9fe46c49a266f051af` |
| `data/readout/truth__ood_ecc.npz` | 7872291 | `d6f3b07de309256019a9a001bd101ea3548fd3dea4f8ece06885f2b1d2f422f5` |
| `data/readout/truth__ood_tight.npz` | 8175430 | `eaee28705d8bfb4ee47dc4b55906a3a080ce529381388880e6aac68c32034d70` |
| `data/readout/truth__ood_wide.npz` | 7550447 | `09adbf8c5da115a62f3b5ce877614e530191ff1bd6d2e9606972c996e554b825` |
