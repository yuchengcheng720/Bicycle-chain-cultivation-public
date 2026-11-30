# MAPPING — origin of the package files

The `route2production_gpu` package is the production subset of the authors' GPU
development code for the route-2 campaign (the BC(5,13) T-block chain). The campaign ran
the production version of this package: its 99 code files are listed with their sha256
in the identity records `data/route2/compliance/identity_*.json` (`algo.package_files`;
the two records list the same files and hashes). The release copy was trimmed from that
version. This file records, per package area, how each file relates to the recorded
version, and lists the current inventory (sha256 and size of every package file).

The release copy differs from the recorded version in three ways:

- **Files not shipped**: 36 of the 99 recorded files are not in the release copy (wave
  scheduler and wave runner, pre-production check modules under `gates/`, a second magna
  core loader and the magna patch and build scripts under `sampler/`, a pipeline check
  hook, and asset generation, deployment-check and record-stamping tools under `tools/`).
- **Text differences** in the 63 shipped files: line endings are LF, comments,
  docstrings and messages are in English and differ in wording from the recorded files,
  and some files carry licence headers that the recorded files do not have. 9 shipped
  files (the empty `__init__.py` files) are byte-identical to the record; for the others
  the sha256 differs from the record.
  Comments that compare a function with "the source" (for example "the source per-shot
  path" or "verbatim as the source") refer to the development code this subset was cut
  from; that code is not shipped.
- **Code edits** in a few shipped files, listed in the table below: checks against
  pre-production check records and the magna core hash-prefix check were removed, the
  two resource toggles `R2P_LOW_VRAM` and `R2P_NO_CUDA_GRAPHS` were added
  (`docs/RUN.md`, "Low-VRAM operation"), and the rollup and hierarchical aggregation
  also accept waves written by the bench alone (see the `campaign/` row).

Because the sha256 of most code files differs, the release copy has its own
`package_code_sha` and does not merge with the campaign products. Whether it reproduces
the campaign is checked by running it: the replay check (`docs/RUN.md`, step A6)
reruns two production waves with their public seeds and compares the accepted count and
the wave `chunk_digest_sha` with the production ledger (`tests/test_replay_reference.py`).

## Origin by area

"Text edits" means comments, docstrings, messages and line endings only.

| Package path | Origin | Changes relative to the recorded version |
|---|---|---|
| `kernels/relay_sched/` | CUDA extension of the Relay-BP batch lockstep scheduler; the device code re-expresses the Relay-BP Triton megakernel of a patched tridec snapshot (Apache-2.0, see the header of `kernel.cu`) | text edits |
| `kernels/ge_micro/` | CUDA extension of the GF(2) elimination used by OSD | text edits |
| `relay/relay_native.py`, `relay/relay_gpu.py` | Relay-BP GPU driver | text edits |
| `relay/tables/edge_tables.py` | edge-table construction of the patched tridec Relay-BP backends (Apache-2.0, see its header) | text edits; output tables pinned by digest in `tests/test_decode_tables.py` |
| `sector/` | soft-output (sector) BP on GPU; the Triton min-sum kernels of `sector_bpgpu.py` derive from the patched tridec snapshot (Apache-2.0, see its header) | text edits |
| `osd/` | GPU OSD and its tie-break helper | text edits |
| `seam/pipeline_gpu.py`, `seam/decode_api.py` | decode pipeline and decode service | text edits |
| `seam/decode_seam.py` | decode-seam backend | text edits; the check of the pre-production check records at construction removed |
| `seam/bench_twopass_fullgpu.py`, `seam/_fullgpu_inproc.py` | whole-chain production bench | text edits; the `R2P_NO_CUDA_GRAPHS` toggle added |
| `seam/bench_store.py`, `seam/bench_tasks.py` | bench store (chunk content digest, `wave_reduced.npz`) and bench task construction; the exact-scalar derivation of `bench_tasks.py` reimplements magna logic (MPL-2.0, see its header) | text edits |
| `seam/gpu_driver/` | GPU sampler driver; the `mg*.py` modules are Python transcriptions of magna sources, and `torch_engine.py` and `derive_gpu.py` reimplement magna logic in PyTorch and NumPy (MPL-2.0, see their headers); `philox_sampler.py`, `nvrtc_engine.py` and `twopass_gpu.py` follow the conventions of magna PR #5 | text edits; `nvrtc_engine.py`: the `R2P_LOW_VRAM` cache release added |
| `sampler/bc_capture_contract.py` | capture contract of the BC sampler | text edits |
| `sampler/magna_core.py` | loading contract of the patched magna core (patches and build recipe: `vendor/magna/PROVENANCE.md`) | text edits; the check of the core's sha256 against a recorded prefix removed |
| `campaign/` (except `campaign/tests/`) | rollup, hierarchical aggregation, settlement and identity modules | text edits; `common.py`, `identity.py`, `rollup.py`, `hieragg.py`: the recorded version required a full A-layer identity record (`identity.json` or `manifest.identity.algo`) and, for reduced waves, a `_COMPLETE` marker; the release copy also accepts a wave written by the bench alone, which has neither: such a wave must carry a self-consistent bench-recorded identity core (`manifest.identity.algo_core`, `core_sha` matching its components) and a bench result (`_work/result.npz`) reporting `pass = true` for the planned shots, and waves are compared by their identity cores when either side lacks a full A layer |
| `campaign/tests/` | pure-CPU tests of `campaign/` | not covered by the identity records (they hash code files outside the test directories only) |
| `config/` | constants of the production configuration | text edits; `campaign.py`: `IDENTITY_ASSET_EXCLUDE` emptied; `decode.py`: the list of check-record files removed; `driver.py`: the magna core hash prefix removed and the two resource toggles added; every other constant equals the recorded `algo.defaults` |
| `tools/chunk_digest.py`, `_paths.py`, `__init__.py` | per-chunk content digest listing; path wiring; package marker | text edits |
| `assets/relay_out/` | production decoder and schedule inputs | the five `.npz` files are byte-identical to the `algo.assets` hashes of the identity records (which also list `relay_out/r00_align_arrays.npz`, not shipped); `meta.json`: note translated; digests pinned in `assets/MANIFEST.sha256` |
| `tests/` | pure-CPU tests of the decode stack and driver, and the pinned replay-check reference | not covered by the identity records (they hash code files outside the test directories only) |
| `README.md`, `requirements/`, `docs/` | written for the release | |

`assets/relay_out/data.npz` holds the decoder inputs: the check and observable matrices of
the full DEM and of the two sectors (scipy sparse matrices stored as pickled object arrays),
their priors and index maps, and 8,000 sample shots (`dets`, used for the decode warm-up).
Because of the object arrays it is loaded with `allow_pickle=True`
(`sector/sector_bp_gpu.py`, `seam/decode_api.py`, `tests/test_decode_tables.py`); load it
only from the pinned bytes of `assets/MANIFEST.sha256`. The `note` of `meta.json` refers to
the header of the script that generated it; that script is not part of the release.

## Not included

- Non-production decoder and bench arms (alternative pipeline hooks, the hybrid
  two-pass bench, an experimental GE arm) and every environment switch that selected
  them.
- The pre-production check framework and its records; acceptance of the package is the
  replay check against the production ledger.
- Wave scheduling: the package ships the bench entry, rollup and settlement only.
- The magna patch tree and its build scripts: they are in `vendor/magna/`; the package
  ships only the loading contract of the built core.

## Current inventory

Excluding `docs/MAPPING.md` itself (self-referential).

| file (package-relative) | sha256 | size |
|---|---|---|
| `README.md` | `5b1742f98f4a4833aa9d5096ebf13e00db13f5188022015fb6b1e74f82e8330e` | 90 lines |
| `__init__.py` | `ed8a6b77e4b681c58942c768da7f5a3984d55fa052f636ee2f263315f1965db4` | 4 lines |
| `_paths.py` | `e508a91a996ba0640e19818304fae87df3eedc429084e43382c1f1fc4a6e21a2` | 26 lines |
| `assets/MANIFEST.sha256` | `8100a3388bf299df560dbdaf98eec575225904ea881744d259436be9c3c48d62` | 6 lines |
| `assets/relay_out/_route2_prescreen.npz` | `527724f8d956b50613177e069ff63827814252fdf1af6543487a43ddba959190` | 7359 bytes |
| `assets/relay_out/data.npz` | `65f94f206555962292cae8fc933069843034c3e4ef8baab65a2cdfab63f30d01` | 1432912 bytes |
| `assets/relay_out/meta.json` | `bef3df781fde6665c668106ca6d57d864c68525965540589527adcb3f2c8314d` | 22 lines |
| `assets/relay_out/philox_prescreen_rows.npz` | `5491a88bcbaf6108ebfe642cc9c495774fcfd193860092e64f9851f37bf40dca` | 118275 bytes |
| `assets/relay_out/philox_word_rows.npz` | `8b16e0dc535eb5c1154477238aa3edfd64459d64d9d6a6cd4cdf44748038de3a` | 1088335 bytes |
| `assets/relay_out/schedule.npz` | `fde3812a35795ca4051e62bf1368ba12dda0c33b8e445cce5f3ac4f5b53ecd2c` | 1630700 bytes |
| `campaign/__init__.py` | `4c27d5cd24ff6b07f83cc126d088c1a5cf42faddba4dfc2b5300b16ccfa052dc` | 18 lines |
| `campaign/common.py` | `d59d01bb4754e6a05180906d81e9daad3256a432e995f4031174b8ad1f817e80` | 743 lines |
| `campaign/hieragg.py` | `1b81ffac15c57bd483ddebf495cdd44a8e255c74d2adda35220f638f593717c6` | 633 lines |
| `campaign/identity.py` | `ad98fcf0f60807b94b29665fbeddec059b8626c7e1ce6ca009bde26c98f3cd50` | 462 lines |
| `campaign/rollup.py` | `f894a5ad1a2a496e9b800549efb97e746a8e0a711888036fc0756b002b0ddda0` | 640 lines |
| `campaign/settle_hist.py` | `8d5b91e99fc847431908ceed8c146c4245d99439b035ea97a0ffae66820cf867` | 317 lines |
| `campaign/tests/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `campaign/tests/synth.py` | `ea157376f5cbcb261f845c1a9a4501630b3aef93267c35494785b81ec4c74c05` | 307 lines |
| `campaign/tests/test_bench_waves.py` | `49ef8b4d77653eca1f0b3f38e1a523dc669cf498db140baa605b4caa63cb7a2a` | 164 lines |
| `campaign/tests/test_hieragg.py` | `7c739d2583606f9f8d57813489f14f13bc6fa5894f9234b1dfdf5047b974d397` | 165 lines |
| `campaign/tests/test_identity.py` | `5346754ce65444d44661864f2a17a1730f7f9205dd77673ac0b44e197b1c378e` | 220 lines |
| `campaign/tests/test_n_cap_hit.py` | `1d4101c2e214723528292ce2df017e94f2e4c424ce54758aac49a7352e6be76c` | 138 lines |
| `campaign/tests/test_proof.py` | `9a6b65679fbdef4f5d36f11ad24a59e2746b491d35aa76027a23696868af29d1` | 270 lines |
| `campaign/tests/test_rollup.py` | `bcd174e90665f498e641b02db9ee620c2e0fb8b6e7f9dc23ad3f34956f6f865b` | 179 lines |
| `campaign/tests/test_settle_hist.py` | `8037ce7c4e602273ab7f4ea316d272bde3769830f39c482467031350417bf918` | 274 lines |
| `campaign/tests/util_compare.py` | `69bbf9e1340edc0cfbde454c1161e1d8378131dd306e89163259ffdc998e5320` | 75 lines |
| `config/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `config/campaign.py` | `4381bbdb7316026dc71910b3054d09a423e0fb8450a604a97b3740714d933496` | 120 lines |
| `config/decode.py` | `3b12397fb4a47544ba7a91dd8c96051246494277987704e62cb4b0f3e0f4d2b1` | 81 lines |
| `config/defaults.py` | `d56459d59c7eb77bbb000c55a2d768edc8ea0cacf6048859ee69eca11783d2ca` | 10 lines |
| `config/driver.py` | `1a097ccf75806a606b4508e189c9d9683a485491109c3fc69a0e8ca0a2dbe003` | 292 lines |
| `docs/DECODER_PROVENANCE.md` | `f0d1dbcaf08550e8e4ed31a22af2393552afd8e58e76f99ac55d96a9fb73e9d6` | 47 lines |
| `docs/KERNEL_INTERFACE.md` | `d707ad9b2187895cc239a0408985874573b32e54e38f3f639c705e54cab43e7d` | 145 lines |
| `docs/RUN.md` | `8b69d91013ae0838add9bc2c4a6af6ab4e8bbf9bfd569d48bd4d124591d445e7` | 151 lines |
| `kernels/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `kernels/ge_micro/bind.cpp` | `30726fe0111885f5dd31834aba7c9e598abcdfac33a1269757b9bd373a8c66d7` | 50 lines |
| `kernels/ge_micro/kernel.cu` | `78abc7539c2b3fbfd0dc03620ddc4a54480fbc1f911373c30b48e0cca14545d5` | 353 lines |
| `kernels/relay_sched/bind.cpp` | `d797b3825f4b2f74b33c1979e0c5a9ed8697c479dd5e2e04c8b3c6fd91829e64` | 610 lines |
| `kernels/relay_sched/kernel.cu` | `6319b2e44ee7644f4f449bebf3345f783b5cbcdc4939508bafac59e2c939888c` | 1285 lines |
| `osd/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `osd/osd_gpu.py` | `a21bd3716e5f3c70e405d044f6823efa24af56fdb4c0d79e27c9aab6d64bcbd3` | 2085 lines |
| `osd/osd_tie_dev.py` | `dae8a3254bf86a7866510dd1031f9ed47a68be4778f112b45193678bddb144a3` | 459 lines |
| `relay/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `relay/relay_gpu.py` | `5e70d0222359f1c7e157b77fcd69b4d43765c9536cd1cae03931de77d4ea6053` | 57 lines |
| `relay/relay_native.py` | `46c0e46087cf4210c636c01316db11213937c27a5d193140d687af8910eb07b5` | 714 lines |
| `relay/tables/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `relay/tables/edge_tables.py` | `e68b1fb15c8da01f4d924cac11556c4b29891817b4e14b44feb4eee067b7b3fc` | 194 lines |
| `requirements/gpu-triton.txt` | `cbb4dcc49fd175fa38b08ea51150df07188043446115aa382374f4bd45ec4226` | 6 lines |
| `requirements/gpu.txt` | `b0138e0fbf453ae7a3255eaaf3b02701d758f8128f83c1d7933f09a7b7591207` | 25 lines |
| `sampler/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `sampler/bc_capture_contract.py` | `3f3f7f38f562f752f57bfbc9d377b5769fdafb94c7aa46248eb0b16cadad4acf` | 72 lines |
| `sampler/magna_core.py` | `3a43c5a7256ac28776d932efd04018c76592add8ee5781562cd3085f541f302b` | 96 lines |
| `seam/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `seam/_fullgpu_inproc.py` | `31c4e2d895272d95081ee66f4a87bc055f6a987310ca7f34ecb4586c1cd57ab9` | 164 lines |
| `seam/bench_store.py` | `a83914e2056a0c321eac39bd3f394ebfeddb6b6631b766df10cbd75177e802b2` | 382 lines |
| `seam/bench_tasks.py` | `193d8f6f7799f7bafcbdf99cf9f1d23150de4191edbcd82685e2aaa442128eac` | 312 lines |
| `seam/bench_twopass_fullgpu.py` | `652a967489bc3cf059a5c84313f2827e475193627dc28cf014defef27430da83` | 923 lines |
| `seam/decode_api.py` | `a87f65f191a02aa0db6a50832bd8fdba9a09e95d5bec2fe74a79b9b0b8c66a98` | 154 lines |
| `seam/decode_seam.py` | `1f5076e490abcd7474cfd302bb89cc624cddbff854f41885eb5e7d200103abb3` | 172 lines |
| `seam/gpu_driver/__init__.py` | `ff17cb4dcf185036d4c1c0251ea9124dcb1d15634d674a8ffd1ce0350912c34e` | 16 lines |
| `seam/gpu_driver/cuda_graph.py` | `2a2c42ee81d4b8ce3f1aa7f3d3c2d6deefa8abbc0468f35327025b15d13386b8` | 268 lines |
| `seam/gpu_driver/derive_gpu.py` | `2832e4049b97488abde694db02e7e5d8af0ad701e8d5cc026d2f7916f3d807db` | 883 lines |
| `seam/gpu_driver/engine_cache.py` | `1d252b7808d90cc248427f157dffb41d813106189a606cb56762e69764a5194c` | 224 lines |
| `seam/gpu_driver/history_batch.py` | `1b9b8fa1b2698990c7efc22f82de70a7da2d75a6d6e25885bc4000630f964d35` | 457 lines |
| `seam/gpu_driver/mgalgebra.py` | `16546b8adb097f92b52a77bdb2fd02ca7b910e1a8478061e29860aaae269c42c` | 327 lines |
| `seam/gpu_driver/mgbits.py` | `93a499dabbf54291fac18a8de65bc4dc2b5acb9eec3850c375e6f6ae4e99af43` | 356 lines |
| `seam/gpu_driver/mgcertificate.py` | `ff90d4a04a0b3b9a655bcb0440fec3f5999bef583fe35871436d554c1a919163` | 83 lines |
| `seam/gpu_driver/mgcontraction.py` | `64409b6b4b5f5a85d6f9b6bbbb3203acd520d0e754af03ab59cc192f9bb1ad44` | 340 lines |
| `seam/gpu_driver/mgexperiment.py` | `9d8a297da2b70b90ce5a8c3925cd24403547476bd90aba225c8fb3c5b5edc442` | 352 lines |
| `seam/gpu_driver/mgnetwork.py` | `f54bff6d458f93342317c3ee2455980cce7e04f3a3d968d0b8926d02b021be76` | 967 lines |
| `seam/gpu_driver/mgphase.py` | `8391741364abaab987c14fc8e50b555559153ef82e7c73edbd8caea310036a4c` | 571 lines |
| `seam/gpu_driver/mgscalar.py` | `a1a9f8722bec238d057646946feb5e8ffa08cf7e9e553e3c5c8a56f432a81116` | 201 lines |
| `seam/gpu_driver/mgstate.py` | `299e58766315bf2e1c8a2edf6b0c3f8c6d518dc467ea9fde49c64f7105a589b1` | 797 lines |
| `seam/gpu_driver/native_build.py` | `a2b8334975bf7e57f59c46dc565705a98b7bcba04e2e1366004fbbddc17094c7` | 62 lines |
| `seam/gpu_driver/nvrtc_engine.py` | `ba14aa99bc2ab56c0bc6430dfba5e2683da7f31747adf4d95508b9f649ce40e1` | 2338 lines |
| `seam/gpu_driver/philox_sampler.py` | `2b35f36500d6153ead68a6d5f446269585b0e8f8dd62c7fd26e002312b1946b6` | 226 lines |
| `seam/gpu_driver/schedule_io.py` | `04569b9403c71d541cda7293c4fd35a64fb770452f9d9a85b1c14980dcc345b9` | 506 lines |
| `seam/gpu_driver/torch_engine.py` | `3b99d218e30646b25a354d09a47a7903092185b8841183abc2825481f0b2bdd5` | 1223 lines |
| `seam/gpu_driver/twopass_gpu.py` | `65fe00c2e9b5ed3ee1408ab1186e1d22ca570d43a9d93ab8be617533bdcacb44` | 788 lines |
| `seam/pipeline_gpu.py` | `13559432ccea2d08846b21790fc0b48652c24bfdac589ff55d6e223b8caf1d5b` | 273 lines |
| `sector/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `sector/gpu_soft.py` | `0c02c98d4f84c557af465757784a2075e2de36dfde823441e01e1a6d46d8c022` | 19 lines |
| `sector/sector_bp_gpu.py` | `f96d283dfd584ab63790b9449288fecdec6da3630b93d041a91098b3600bcfd3` | 174 lines |
| `sector/sector_bpgpu.py` | `334431b32dc7fb7290b34bf286aa4967750c52b5a988a32ad01c696064139bb9` | 799 lines |
| `tests/test_decode_static.py` | `6aae1d1131a96210a6982d9344e62532b99466a4ab1800b4ef2670a5852ddd2c` | 99 lines |
| `tests/test_decode_tables.py` | `a375bdebd37fe6a5d60fdeb61693c8884909123245d50811873984e721c89a7e` | 90 lines |
| `tests/test_driver_config.py` | `77bb77a961c506945dc13f5f6eadb96ffaac76da95f14aab11e8972c7f2caba6` | 272 lines |
| `tests/test_driver_store.py` | `122251a605ccfacf4449dc4ff5d95efc4e7ced5d3492dce0c1437a232a4dbffc` | 373 lines |
| `tests/test_init_kernel_static.py` | `9890ed39c8a4add07b2abb981629a6c9ffc109e78bd8e2a57824e11282d0fb1f` | 49 lines |
| `tests/test_replay_reference.py` | `a9aeb276cc538197508072181da42b61f622b005f9c9d307b9d358a0043f9626` | 125 lines |
| `tools/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | 0 lines |
| `tools/chunk_digest.py` | `befc02de16052008287bae83d4d8f4a80cd233aa65079cbf7600863bafd4adb8` | 83 lines |
