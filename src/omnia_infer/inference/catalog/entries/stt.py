"""Speech-recognition models: Whisper, converted for faster-whisper (CTranslate2), moved byte for
byte from 0.5's ``managed/pins/models/speech_models.py`` (itself identical to Omnia's own
``speech_server.py`` pins).

Since 0.20 (D35) every id also has an MLX variant for Apple silicon's GPU (mlx-whisper): fp16
from ``mlx-community``'s conversions, except large-v3, which runs 8-bit only (fp16 would need
over 4 GB of unified memory; every variant stays within 3300 MiB, so it fits beside a 4B chat
model on a 16 GB Mac). Its files go to ``mlx/`` inside the model's folder: both variants write a
``config.json``. Each MLX variant's need is the worker's measured peak footprint on an M4
(Apple's ``phys_footprint_peak``, a 30 s clip with word timestamps) times 1.15, rounded up to
100 MiB; a ``.en`` model needs what its multilingual twin does.
"""

from __future__ import annotations

from typing import Optional

from omnia_infer.client.schemas.values import Kind, Mode
from omnia_infer.devices.machine import PlatformPattern
from omnia_infer.inference.catalog.models import ModeFit, ModelSpec, ModelVariant, PinnedAsset

#: Where the MLX variant runs: Apple silicon's GPU, nowhere else.
_APPLE_GPU = PlatformPattern("macos", "arm64", "metal")
#: The MLX variant's folder inside the model's: apart from faster-whisper's files (both write
#: ``config.json``).
_MLX_FOLDER = "mlx"


def _mlx_variant(repo: str, revision: str, files: tuple, needs_mib: int) -> ModelVariant:
    assets = tuple(PinnedAsset.huggingface(repo, revision, path, size, sha256,
                                           folder=_MLX_FOLDER)
                   for path, size, sha256 in files)
    return ModelVariant(engine="mlx_whisper", modes=(Mode.GPU,), platforms=(_APPLE_GPU,),
                        assets=assets, fit={Mode.GPU: ModeFit(needs_mib)})


def _whisper(name: str, repo: str, revision: str, files: tuple, *, cpu: ModeFit,
            gpu: ModeFit, mlx: Optional[ModelVariant] = None) -> ModelSpec:
    assets = tuple(PinnedAsset.huggingface(repo, revision, path, size, sha256)
                   for path, size, sha256 in files)
    fit = {Mode.CPU: cpu, Mode.GPU: gpu}
    faster_whisper = ModelVariant(engine="faster_whisper", modes=(Mode.CPU, Mode.GPU),
                                  assets=assets, fit=fit)
    return ModelSpec(
        id=f"whisper-{name}", kind=Kind.STT, name=f"Whisper {name}", licence="MIT",
        family="Whisper", size_label=name,
        language="en" if name.endswith(".en") else "multilingual",
        variants=(faster_whisper, mlx) if mlx is not None else (faster_whisper,))


SPEECH_MODELS: tuple[ModelSpec, ...] = (
    _whisper("tiny", "Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356", (
        ("config.json", 2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
        ("model.bin", 75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
        ("tokenizer.json", 2203239,
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        ("vocabulary.txt", 459861,
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    ), cpu=ModeFit(300), gpu=ModeFit(500),
    mlx=_mlx_variant("mlx-community/whisper-tiny-mlx",
                     "6caf9c55601caafbe6508a8b0d216bdf4783c4e8", (
        ("config.json", 262, "aaff20ce8f69beddee3fe0cc1e08f4e92f58586cb9f12ba00a6f73cbfec1cb1c"),
        ("weights.npz", 74418540,
        "0e03a5993d6eea43b07ee2dcc772b0e4cef5bb227257dacc24bf289387d49186"),
    ), 800)),
    _whisper("tiny.en", "Systran/faster-whisper-tiny.en",
            "0d3d19a32d3338f10357c0889762bd8d64bbdeba", (
        ("config.json", 2317, "14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5"),
        ("model.bin", 75537502, "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a"),
        ("tokenizer.json", 2128466,
        "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
        ("vocabulary.txt", 422309,
        "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    ), cpu=ModeFit(300), gpu=ModeFit(500),
    mlx=_mlx_variant("mlx-community/whisper-tiny.en-mlx",
                     "5f4dafbb28e62a53c1b10426ff7eed36ca733bf7", (
        ("config.json", 262, "452e616242261333a661bc86db762b3720d6cc7e2eccd3d8e19a631871c26dd9"),
        ("weights.npz", 74417804,
        "4627203f0807d6496dda0d200e893b04ff24c98e73aa51c485c06203a0330b17"),
    ), 800)),
    _whisper("base", "Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", (
        ("config.json", 2309, "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"),
        ("model.bin", 145217532,
        "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
        ("tokenizer.json", 2203239,
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        ("vocabulary.txt", 459861,
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    ), cpu=ModeFit(400), gpu=ModeFit(700),
    mlx=_mlx_variant("mlx-community/whisper-base-mlx",
                     "1e3e249fb8d01c655324bd6841b1deadffd6d04c", (
        ("config.json", 262, "737220a6d958b3ad48e78f840fa991556266983c84ea2ca40e413389c62e4c2f"),
        ("weights.npz", 143724204,
        "2f57d5f3ef473054c638961f90716f4ee415e8108de81313eccb2c5fd62eff0b"),
    ), 1000)),
    _whisper("base.en", "Systran/faster-whisper-base.en",
            "3d3d5dee26484f91867d81cb899cfcf72b96be6c", (
        ("config.json", 2227, "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb"),
        ("model.bin", 145216508,
        "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"),
        ("tokenizer.json", 2128466,
        "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
        ("vocabulary.txt", 422309,
        "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    ), cpu=ModeFit(400), gpu=ModeFit(700),
    mlx=_mlx_variant("mlx-community/whisper-base.en-mlx",
                     "aa0678c3466ed62c5c6114ec600a0e1f96820089", (
        ("config.json", 262, "b0f55e86f8092c1188306dc346742253f759aecea0da7b00ae526e566fd53b14"),
        ("weights.npz", 143723132,
        "b6c8ee500656e04e8e57c2949a5253f0dda002ba36cd1561846574dbcf01132e"),
    ), 1000)),
    _whisper("small", "Systran/faster-whisper-small",
            "536b0662742c02347bc0e980a01041f333bce120", (
        ("config.json", 2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
        ("model.bin", 483546902,
        "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
        ("tokenizer.json", 2203239,
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        ("vocabulary.txt", 459861,
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    ), cpu=ModeFit(900), gpu=ModeFit(1400),
    mlx=_mlx_variant("mlx-community/whisper-small-mlx",
                     "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e", (
        ("config.json", 266, "e8f58e638208af66d5d5d67801259dc7a12d199e971967a9f9d33a8e3635668e"),
        ("weights.npz", 481307592,
        "55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5"),
    ), 1800)),
    _whisper("small.en", "Systran/faster-whisper-small.en",
            "d1d751a5f8271d482d14ca55d9e2deeebbae577f", (
        ("config.json", 2657, "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"),
        ("model.bin", 483545366,
        "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
        ("tokenizer.json", 2128466,
        "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
        ("vocabulary.txt", 422309,
        "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    ), cpu=ModeFit(900), gpu=ModeFit(1400),
    mlx=_mlx_variant("mlx-community/whisper-small.en-mlx",
                     "52a88bf6e98b114a210c21bb83e22d6e1505cb73", (
        ("config.json", 266, "40028e43687458e79ba89cc16bf14184c5414a5cbc00fd511f8f78d138647afd"),
        ("weights.npz", 481306200,
        "1bb29b030aca711a035f7a084a0eefac6251ecc2bdd356fa748858fbad082f5a"),
    ), 1800)),
    _whisper("medium", "Systran/faster-whisper-medium",
            "08e178d48790749d25932bbc082711ddcfdfbc4f", (
        ("config.json", 2257, "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"),
        ("model.bin", 1527906378,
        "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
        ("tokenizer.json", 2203239,
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
        ("vocabulary.txt", 459861,
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    ), cpu=ModeFit(2000), gpu=ModeFit(2900),
    mlx=_mlx_variant("mlx-community/whisper-medium-mlx",
                     "7fc08c4eac4c316526498f147dfdee6f6303f975", (
        ("config.json", 268, "3ff0b3f17a5a3a614327ffd835a3c8f6c78f39cbd39e84dbff4b0ae267c4d2e4"),
        ("weights.npz", 1524924912,
        "10b597c2bcb1bcc38b2d3d24cd4f0885f461a7cd70e8444d6ad5a763ece549ea"),
    ), 3100)),
    _whisper("medium.en", "Systran/faster-whisper-medium.en",
            "a29b04bd15381511a9af671baec01072039215e3", (
        ("config.json", 2643, "4a1848ebabe7938d9797c15a2e8e4ce1d36e6fd4a43d096ae5955257c67c7962"),
        ("model.bin", 1527904330,
        "11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b"),
        ("tokenizer.json", 2128466,
        "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
        ("vocabulary.txt", 422309,
        "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    ), cpu=ModeFit(2000), gpu=ModeFit(2900),
    mlx=_mlx_variant("mlx-community/whisper-medium.en-mlx",
                     "8d0335069b551e8586b8a4680674403d9417dfe4", (
        ("config.json", 268, "20f1b6b70cab52e6669c2a095fd3bcc16aa25c7e367d29060f876d4728832b45"),
        ("weights.npz", 1524923056,
        "66cda8c3df03af0b922764620d46734240ab82c54348c5848238c8604bdadbdb"),
    ), 3100)),
    _whisper("large-v3", "Systran/faster-whisper-large-v3",
            "edaa852ec7e145841d8ffdb056a99866b5f0a478", (
        ("config.json", 2394, "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9"),
        ("model.bin", 3087284237,
        "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
        ("preprocessor_config.json", 340,
        "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
        ("tokenizer.json", 2480617,
        "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
        ("vocabulary.json", 1068114,
        "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
    ), cpu=ModeFit(3800, viable=False), gpu=ModeFit(4700),
    mlx=_mlx_variant("mlx-community/whisper-large-v3-mlx-8bit",
                     "04ca5b03c22d72ddf4f4b2d808a28bf9902fb71a", (
        ("config.json", 342, "ac4c54c7011f31fe9d97cea8217b434799f997106c9638d0114f04ebbb65dc08"),
        ("weights.npz", 1707566240,
        "890ee7a120c2cc239b7a17fefed7726df9feaec5488f2e02a0eda909beac5749"),
    ), 3300)),
    _whisper("large-v3-turbo", "dropbox-dash/faster-whisper-large-v3-turbo",
            "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf", (
        ("config.json", 2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
        ("model.bin", 1617884929,
        "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
        ("preprocessor_config.json", 340,
        "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
        ("tokenizer.json", 2710337,
        "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
        ("vocabulary.json", 1068114,
        "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
    ), cpu=ModeFit(2000, viable=False), gpu=ModeFit(2500),
    mlx=_mlx_variant("mlx-community/whisper-large-v3-turbo",
                     "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", (
        ("config.json", 268, "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379"),
        ("weights.safetensors", 1613977612,
        "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6"),
    ), 2900)),
)
