# ruff: noqa: E501
"""Generated from ``deploy/deps/manifest.toml`` by ``omnia-infer deps generate``: do not edit
(D39). Every model variant's weights, by ``[[weights]]`` id: what the
catalog's entries pin (``WEIGHTS["<model id>/<format>"]``).

    WEIGHTS   id -> the variant's PinnedAssets, in the manifest's order
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

from omnia_infer.library.catalog.models import PinnedAsset


def _hf(repo: str, revision: str, folder: str, files: str) -> tuple[PinnedAsset, ...]:
    """``files``: one ``<path> <size> <sha256>`` a line (one line a file keeps this
    module short as the catalog grows)."""
    return tuple(PinnedAsset.huggingface(repo, revision, path, int(size), sha256,
                                         folder=folder)
                 for path, size, sha256 in (line.split() for line in files.split("\n")
                                            if line))


WEIGHTS: Mapping[str, tuple[PinnedAsset, ...]] = MappingProxyType({
    "all-minilm-l6-v2/onnx":
        _hf(
            "sentence-transformers/all-MiniLM-L6-v2",
            "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "", """
tokenizer.json 466247 be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
onnx/model.onnx 90405214 6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452
"""),
    "cmudict/g2p":
        (
            PinnedAsset(
                "https://raw.githubusercontent.com/cmusphinx/cmudict/"
                "74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
                3618488,
                "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
                "g2p/cmudict.dict"),
        ),
    "distil-whisper-large-v3/ct2":
        _hf(
            "Systran/faster-distil-whisper-large-v3",
            "c3058b475261292e64a0412df1d2681c06260fab", "", """
config.json 2690 90c55f775cc4e0bb17293d0bf12f96557a486f20dea886fabd8e6075a3588b21
model.bin 1512927867 b79368e19b6623813609431a6e5ee309a71506701ebc49fd7820e692dec7c5f5
preprocessor_config.json 340 7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711
tokenizer.json 2480617 6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca
vocabulary.json 1068114 c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1
"""),
    "distil-whisper-large-v3/mlx":
        _hf(
            "mlx-community/distil-whisper-large-v3",
            "e1c3c155644be59f8b477c0186719442f7e3fbb0", "mlx", """
config.json 268 ee36db379cd5a9aec87c890dc87199e48affac2a5d8f077e1f2b98068a95afd7
weights.npz 1509130112 dacfaf0b80d75c8b217a77a1e1da49d935a17a7581618f4811bd1e94aa7a92d5
"""),
    "distil-whisper-medium.en/ct2":
        _hf(
            "Systran/faster-distil-whisper-medium.en",
            "80ddfce281f77766d8943d63109199fc8145dfa5", "", """
config.json 2574 8fbd09f4b35e38db19b1cf43ed4d812b8da7c6b791aafbc93b37dc82f198ab70
model.bin 788826555 d4cb75d823dcd2647191064da76f026774c06c036908f38456165368d0e2d66a
preprocessor_config.json 339 a6a76d28c93edb273669eb9e0b0636a2bddbb1272c3261e47b7ca6dfdbac1b8d
tokenizer.json 2405678 79eb6cded9fd5d31cc83def0bc5fc9b3afa4973df1da4c7fbc89c44adfa8fe32
vocabulary.json 825480 4dadfee7c4a871665f65c06037f5f5ec893fb2d7f5eb4cf11063618e31dbe11a
"""),
    "distil-whisper-medium.en/mlx":
        _hf(
            "mlx-community/distil-whisper-medium.en",
            "ee427a6c8fab52819a73f3d466cf140d60f2e1d5", "mlx", """
config.json 267 024b0154af672b81c092430dde44993232ecb3c8d661ff5ee755618c9665c306
weights.npz 785801552 b33bec7108952dff40a7fec341854e0d019b6a556cf9d8ec62ec07fe6fa5055a
"""),
    "distil-whisper-small.en/ct2":
        _hf(
            "Systran/faster-distil-whisper-small.en",
            "ef77d90526ccd62cde3808ee70626a01e5cf83e4", "", """
config.json 2812 b571ae8022a34c1df50876a65b5f813a5c22e5ee3b87bc0e4db5662dfc9c2c3d
model.bin 332308257 1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7
preprocessor_config.json 339 a6a76d28c93edb273669eb9e0b0636a2bddbb1272c3261e47b7ca6dfdbac1b8d
tokenizer.json 2405466 c9c77688528c0509abbd41873edab16384b8f041531b1d3092ab4d1d83a02a50
vocabulary.json 825480 4dadfee7c4a871665f65c06037f5f5ec893fb2d7f5eb4cf11063618e31dbe11a
"""),
    "gemma-4-26b-a4b-it/gguf":
        _hf("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", "", """
gemma-4-26B-A4B-it-UD-Q4_K_M.gguf 16947541728 f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f
"""),
    "kokoro-82m/model":
        _hf("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987", "", """
config.json 2351 5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f
kokoro-v1_0.pth 327212226 496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4
"""),
    "kokoro-82m/voices":
        _hf("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987", "", """
voices/af_alloy.pt 523425 6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3
voices/af_aoede.pt 523425 c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4
voices/af_bella.pt 523425 8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6
voices/af_heart.pt 523425 0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff
voices/af_jessica.pt 523435 cdfdccb8cc975aa34ee6b89642963b0064237675de0e41a30ae64cc958dd4e87
voices/af_kore.pt 523420 8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d
voices/af_nicole.pt 523430 c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da
voices/af_nova.pt 523420 e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2
voices/af_river.pt 523425 e149459bd9c084416b74756b9bd3418256a8b839088abb07d463730c369dab8f
voices/af_sarah.pt 523425 49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9
voices/af_sky.pt 523351 c799548aed06e0cb0d655a85a01b48e7f10484d71663f9a3045a5b9362e8512c
voices/am_adam.pt 523420 ced7e284aba12472891be1da3ab34db84cc05cc02b5889535796dbf2d8b0cb34
voices/am_echo.pt 523420 8bcfdc852bc985fb45c396c561e571ffb9183930071f962f1b50df5c97b161e8
voices/am_eric.pt 523420 ada66f0eefff34ec921b1d7474d7ac8bec00cd863c170f1c534916e9b8212aae
voices/am_fenrir.pt 523430 98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a
voices/am_liam.pt 523420 c82550757ddb31308b97f30040dda8c2d609a9e2de6135848d0a948368138518
voices/am_michael.pt 523435 9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37
voices/am_onyx.pt 523420 e8452be16cd0f6da7b4579eaf7b1e4506e92524882053d86d72b96b9a7fed584
voices/am_puck.pt 523420 dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223
voices/am_santa.pt 523425 7f2f7582fa2b1f160e90aafe6d0b442a685e773608b6667e545d743b073e97a7
voices/bf_alice.pt 523425 d292651b6af6c0d81705c2580dcb4463fccc0ff7b8d618a471dbb4e45655b3f3
voices/bf_emma.pt 523420 d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701
voices/bf_isabella.pt 523440 cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd
voices/bf_lily.pt 523420 6e09c2e481e2d53004d7e5ae7d3a325369e130a6f45c35a6002de75084be9285
voices/bm_daniel.pt 523430 fc3fce4e9c12ed4dbc8fa9680cfe51ee190a96444ce7c3ad647549a30823fc5d
voices/bm_fable.pt 523425 d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c
voices/bm_george.pt 523430 f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b
voices/bm_lewis.pt 523425 b5204750dcba01029d2ac9cec17aec3b20a6d64073c579d694a23cb40effbd0e
"""),
    "moonshine-base/onnx":
        _hf(
            "csukuangfj/sherpa-onnx-moonshine-base-en-int8",
            "052b0798ad1bf046a140fdd4efcd9426530fa3f5", "onnx", """
preprocess.onnx 14077290 ffa630d395c5ccf76f5d4954be5b882df76aaf6491519ec01fd82ea7a3819fb2
encode.int8.onnx 50311494 7e38770f776f2e5583a53b052936005df2ba5c833d7e09c2a5fd796b94bf73e2
uncached_decode.int8.onnx 122120451 c01f4b35093bcac20d352d23a75a539e772964579f9d024a90e5e6f09cae9987
cached_decode.int8.onnx 99983837 2db74e51cedf64a8b1be3c8192e0bb5e4923af0e90bd9e87f8e8771873f8ea03
tokens.txt 436688 1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea
"""),
    "moonshine-tiny/onnx":
        _hf(
            "csukuangfj/sherpa-onnx-moonshine-tiny-en-int8",
            "bf2b762c076d8ea61e2af0b3851c9564fb77552e", "onnx", """
preprocess.onnx 6800738 f33addce61a143460fe753b5ee5b7db255e5140b5b779c065b94f6c83ff0bf4e
encode.int8.onnx 18249187 8774dfba578de027ec6595c2c654a0836434489bc963a0db124a7f181f571acb
uncached_decode.int8.onnx 53216096 216737000dd5881a17aa043f6bbd286add33e4c3b0ae257153e2ec15438bdc41
cached_decode.int8.onnx 45264830 2aff28bba6a03d8dcf5c9feac45462629bae37317442299f28115ad09da773f6
tokens.txt 436688 1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea
"""),
    "nemotron-speech-streaming-en-0.6b/nemo":
        _hf(
            "nvidia/nemotron-speech-streaming-en-0.6b",
            "ebe59e5a817142986528bbbee5dba8db7b38ed50", "nemo", """
nemotron-speech-streaming-en-0.6b.nemo 2473041920 283638054c44f6794e74fe9af9048d78a6d9d6c058c12131856c7859a62ac9cd
"""),
    "parakeet-tdt-0.6b-v2/mlx":
        _hf(
            "mlx-community/parakeet-tdt-0.6b-v2",
            "8ae155301e23d820d82aa60d24817c900e69e487", "mlx", """
config.json 36176 9bd323e60afe2615c983a5d9fc3a2c0470df2a03edf90c0f861bd59509d07264
model.safetensors 2471559904 b958c37a6baa6874a279108755c8f2818e27bf647d72d54800a234a421341dfe
"""),
    "parakeet-tdt-0.6b-v2/onnx":
        _hf(
            "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
            "84b478d541cdbf0c296a7ab5f1e20a6f8f998114", "onnx", """
encoder.int8.onnx 652282309 92a10bd9c23936ea0566c29f963bc57c2a5df4261b6a8921c39abea66557ca8b
decoder.int8.onnx 7257753 4d097bae3bac5c96018d5293ba39f1b657296102b142affda40378f38b020f41
joiner.int8.onnx 1739080 77a29f3e5ac7d37074e0af465391b80f314015d5b97f0f90c6c7767f1d56f428
tokens.txt 9384 ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d
"""),
    "parakeet-tdt-0.6b-v3/mlx":
        _hf(
            "mlx-community/parakeet-tdt-0.6b-v3",
            "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15", "mlx", """
config.json 244093 f320f1292511f34ec47f513755fe20fd01dbfc09a925d42730e66059a6e1ef4c
model.safetensors 2508288736 05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592
"""),
    "parakeet-tdt-0.6b-v3/onnx":
        _hf(
            "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
            "47ae16ffe8296c615b38407145d645adf5f9e8c0", "onnx", """
encoder.int8.onnx 653312901 269c3819b33395c9a85b68afa6378d76cb52ccb2f38cb9e657285c23e0a1ebe8
decoder.int8.onnx 11845274 0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5
joiner.int8.onnx 6355277 cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98
tokens.txt 93939 d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d
"""),
    "piper-vi_VN-vais1000-medium/onnx":
        (
            PinnedAsset(
                "https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/"
                "medium/vi_VN-vais1000-medium.onnx?download=true",
                63201294,
                "ec7c89e2c85f4d1edc24b6120c18aaf1bda614f06b511567eb9c7c0de15e2dab",
                "vi_VN-vais1000-medium.onnx"),
            PinnedAsset(
                "https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/"
                "medium/vi_VN-vais1000-medium.onnx.json?download=true",
                4860,
                "fafb9da1354ed4b77c31af228ed41fb41cd825c14cffa105454b25e6ae751ee0",
                "vi_VN-vais1000-medium.onnx.json"),
        ),
    "pp-ocrv6-small/onnx":
        (
            PinnedAsset(
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/"
                "det/PP-OCRv6_det_small.onnx",
                9929594,
                "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
                "detector.onnx"),
            PinnedAsset(
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/"
                "rec/PP-OCRv6_rec_small.onnx",
                21234383,
                "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
                "recognizer.onnx"),
        ),
    "qwen2.5-14b-instruct/awq":
        _hf("Qwen/Qwen2.5-14B-Instruct-AWQ", "539535859b135b0244c91f3e59816150c8056698", "", """
config.json 841 0c174aa8d52f5dec4c2e0d4b3ec4b1ff261d16bb80b58f03c1c06528e6ed6640
generation_config.json 243 9df8ac8558514924f3481a609f1e5590ab4416efc600b12ad805155d79581c59
merges.txt 1671839 599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3
model.safetensors.index.json 107402 ffa9ad9dba1428d7e924ab03ab51b28865ddfad58b60f4d3d786f4f811a723cc
model-00001-of-00003.safetensors 3988804408 4e874dc3b1febb5b22fe74a8793066ae430d90cdbc51765d0a4eb44a82a1fbbd
model-00002-of-00003.safetensors 3968309440 b3b25da74cc854cdc726956f8152f1dda8519c7bb7d4724ac12c1312463e61c8
model-00003-of-00003.safetensors 2023056736 25b97bf28033ed4560387293ce76bd3dc55a22882fea005a10c137b6478dae85
tokenizer.json 7031645 c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
tokenizer_config.json 7305 5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583
vocab.json 2776833 ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
"""),
    "qwen3-1.7b-q4_k_m/gguf":
        _hf("unsloth/Qwen3-1.7B-GGUF", "d7f544eead698dbd1f15126ef60b45a1e1933222", "", """
Qwen3-1.7B-Q4_K_M.gguf 1107409472 b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897
"""),
    "qwen3-4b-instruct-2507-q4_k_m/gguf":
        _hf(
            "unsloth/Qwen3-4B-Instruct-2507-GGUF",
            "a06e946bb6b655725eafa393f4a9745d460374c9", "", """
Qwen3-4B-Instruct-2507-Q4_K_M.gguf 2497281120 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
"""),
    "qwen3-4b-instruct-2507-q4_k_m/mlx":
        _hf(
            "mlx-community/Qwen3-4B-Instruct-2507-4bit",
            "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b", "mlx", """
added_tokens.json 707 c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680
chat_template.jinja 4040 40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541
config.json 938 574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849
generation_config.json 238 835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48
merges.txt 1671853 8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5
model.safetensors 2263022417 2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f
model.safetensors.index.json 63964 388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777
special_tokens_map.json 613 76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd
tokenizer.json 11422654 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
tokenizer_config.json 5440 4397cc477eb6d79715ccd2000accd6b3531928f30029665832fa1b255f24d2b9
vocab.json 2776833 ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910
"""),
    "sdxl-turbo/fp16":
        _hf("stabilityai/sdxl-turbo", "71153311d3dbb46851df1931d3ca6e939de83304", "", """
model_index.json 685 c3c2f99e3e94b5940bb072f7cf66858ab05d115dc5899b3cb36a7781e91769e0
scheduler/scheduler_config.json 459 13847eb34084bc56e9f8b10f84d2c650cf8cb00016b2530429af0b894d4e1aa2
text_encoder/config.json 565 f73737aca344421ae12c5302aad65570218d4911872ac2e656d685a23bee270a
text_encoder/model.fp16.safetensors 246144152 660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd
text_encoder_2/config.json 575 d798a4e0dea19feb3e4f17d311e02507055ce3ee81d015a43123517433f2a7ef
text_encoder_2/model.fp16.safetensors 1389382176 ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4
tokenizer/merges.txt 524619 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a
tokenizer/special_tokens_map.json 586 6a757fc443f84ad1def3b893aac3858178f2a1513e3cf97b35ff131b5d88edd5
tokenizer/tokenizer_config.json 704 7eb36a76a02551ce8583dbee08d062e672997a5fe1db82ebc642d88c7e79cc96
tokenizer/vocab.json 1059962 e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349
tokenizer_2/merges.txt 524619 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a
tokenizer_2/special_tokens_map.json 460 f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6
tokenizer_2/tokenizer_config.json 855 516314ccab66918d7cb647480ac27abd3520d14e1e5825aac99f50c851c16071
tokenizer_2/vocab.json 1059962 e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349
unet/config.json 1776 6ae877bd8daca6088f44c6251e07d7e252da53ace0d5895a0c6cbcbd5c132cb4
unet/diffusion_pytorch_model.fp16.safetensors 5135149760 48fa46161a745f48d4054df3fe13804ee255486bca893403b60373c188fd1bdb
vae/config.json 607 85a181424a5fd0cc292e44e467be66a5263976eee1baf36d208133f9d49d4269
vae/diffusion_pytorch_model.fp16.safetensors 167335342 02ee4bd18e5d16e7fe5fc5b85b4aefa2cba6db28897f674226c9d6ddd2f34f06
"""),
    "silero-vad/onnx":
        (
            PinnedAsset(
                "https://raw.githubusercontent.com/snakers4/silero-vad/"
                "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx",
                2204103,
                "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
                "silero_vad.onnx"),
        ),
    "vieneu-tts-v3-turbo/codec":
        _hf(
            "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",
            "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae", "codec", """
codec_browser_onnx_meta.json 17036 3e291c883bb7d11ff2fe8e964e3e495519760358859f35c951254c7741592731
moss_audio_tokenizer_decode_full.onnx 681902 0fbbafe3fd4afa2a019af5c5ced204af6e2d1db044fa40f021525d2aee95b4ac
moss_audio_tokenizer_decode_shared.data 44198912 e69d52e0f4e84ca27850557ee54face46632d3a5a16c89bd246c7c408466dcad
moss_audio_tokenizer_decode_step.onnx 351400 9527c86a29e1837edec1f74db57d5eeaadb3a715af3382703566460afed25855
"""),
    "vieneu-tts-v3-turbo/onnx":
        _hf("pnnbao-ump/VieNeu-TTS-v3-Turbo", "b5daee790bf7f94da74232259b4d8388dd2b80a7", "", """
onnx_update/config.json 2152 17d89d414ee302a82db7b330bf57b4cdf8541569392119c81f552178cafcb79b
onnx_update/tokenizer.json 22320 6cc6bcbe380b8c37bd9f2514e37c5dfa3e00e122c6e3125dae5c4afe48e39158
onnx_update/vieneu_acoustic_cached.onnx 7207223 f631e3387c788c3d8b9a5ac5df94952af5bc4c4d1049ff8a751e76a246fff2d4
onnx_update/vieneu_backbone_shared.data 415319040 c7c072193db33d0542457e2612c7272c44c4279d1cafaf0aa4c379964911db2f
onnx_update/vieneu_decode_step.onnx 306134 bedc379cea61ea5d616312750d95ad3924e055856662d19187a889a5edc24ceb
onnx_update/vieneu_prefill.onnx 324499 27f8b064f6b57b5448e95d095f1959588c005d614678045c2b97ecccf3b7a0f7
onnx_update/vieneu_v3_heads.npz 52219622 fb22484baa424bbb775133a6e5f0d00d6299b2b256fbe3312a864b85b9aed01e
"""),
    "viet-tts/pt":
        _hf("dangvansam/viet-tts", "4a855522ff4bd8d3ee2c356c2fc62ef691e2102e", "", """
config.yaml 4200 6e29bf4627dd5e5a426f2132a31f99cdb7c55fbc38355d071b31cd708e7cb69e
flow.pt 419901370 1411de192039a21d53f0bf1968feb50586ce71d81ea1443f8163f4d1c46c5455
hift.pt 81896716 91e679b6ca1eff71187ffb4f3ab0444935594cdcc20a9bd12afad111ef8d6012
llm.pt 1260740644 c1773e5afe16a88ee82e33cf510a07717ce1346d2e74856733d72dc297a9a017
speech_embedding.onnx 28303423 a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73
speech_tokenizer.onnx 522625011 56285ddd4a83e883ee0cb9f8d69c1089b53a94b1f78ff7e4a0224a27eb4cb486
"""),
    "wav2vec2-phonemes-large/onnx":
        _hf(
            "onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX",
            "c69750f5043e5e1f8a71ab95dd3b98338c280c92", "", """
config.json 2382 428b7781d080ad9463dca0e17e5066073cb691bfc14a178a85e76ac79c1f4a0f
preprocessor_config.json 212 a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335
vocab.json 4637 d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0
onnx/model_quantized.onnx 317712852 3d1479b5c70836645a4310902479f7f7e8bbc8c16c58745d918804f4f6f9d120
"""),
    "whisper-base.en/ct2":
        _hf("Systran/faster-whisper-base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c", "", """
config.json 2227 f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb
model.bin 145216508 2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef
tokenizer.json 2128466 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt 422309 ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
"""),
    "whisper-base.en/mlx":
        _hf(
            "mlx-community/whisper-base.en-mlx",
            "aa0678c3466ed62c5c6114ec600a0e1f96820089", "mlx", """
config.json 262 b0f55e86f8092c1188306dc346742253f759aecea0da7b00ae526e566fd53b14
weights.npz 143723132 b6c8ee500656e04e8e57c2949a5253f0dda002ba36cd1561846574dbcf01132e
"""),
    "whisper-base/ct2":
        _hf("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", "", """
config.json 2309 56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a
model.bin 145217532 d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9
tokenizer.json 2203239 fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab
vocabulary.txt 459861 34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913
"""),
    "whisper-base/mlx":
        _hf("mlx-community/whisper-base-mlx", "1e3e249fb8d01c655324bd6841b1deadffd6d04c", "mlx", """
config.json 262 737220a6d958b3ad48e78f840fa991556266983c84ea2ca40e413389c62e4c2f
weights.npz 143724204 2f57d5f3ef473054c638961f90716f4ee415e8108de81313eccb2c5fd62eff0b
"""),
    "whisper-large-v3-turbo/ct2":
        _hf(
            "dropbox-dash/faster-whisper-large-v3-turbo",
            "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf", "", """
config.json 2263 b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e
model.bin 1617884929 e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da
preprocessor_config.json 340 7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711
tokenizer.json 2710337 297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd
vocabulary.json 1068114 c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1
"""),
    "whisper-large-v3-turbo/mlx":
        _hf(
            "mlx-community/whisper-large-v3-turbo",
            "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", "mlx", """
config.json 268 b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379
weights.safetensors 1613977612 951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6
"""),
    "whisper-large-v3/ct2":
        _hf("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478", "", """
config.json 2394 a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9
model.bin 3087284237 69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1
preprocessor_config.json 340 7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711
tokenizer.json 2480617 6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca
vocabulary.json 1068114 c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1
"""),
    "whisper-large-v3/mlx":
        _hf(
            "mlx-community/whisper-large-v3-mlx-8bit",
            "04ca5b03c22d72ddf4f4b2d808a28bf9902fb71a", "mlx", """
config.json 342 ac4c54c7011f31fe9d97cea8217b434799f997106c9638d0114f04ebbb65dc08
weights.npz 1707566240 890ee7a120c2cc239b7a17fefed7726df9feaec5488f2e02a0eda909beac5749
"""),
    "whisper-medium.en/ct2":
        _hf("Systran/faster-whisper-medium.en", "a29b04bd15381511a9af671baec01072039215e3", "", """
config.json 2643 4a1848ebabe7938d9797c15a2e8e4ce1d36e6fd4a43d096ae5955257c67c7962
model.bin 1527904330 11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b
tokenizer.json 2128466 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt 422309 ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
"""),
    "whisper-medium.en/mlx":
        _hf(
            "mlx-community/whisper-medium.en-mlx",
            "8d0335069b551e8586b8a4680674403d9417dfe4", "mlx", """
config.json 268 20f1b6b70cab52e6669c2a095fd3bcc16aa25c7e367d29060f876d4728832b45
weights.npz 1524923056 66cda8c3df03af0b922764620d46734240ab82c54348c5848238c8604bdadbdb
"""),
    "whisper-medium/ct2":
        _hf("Systran/faster-whisper-medium", "08e178d48790749d25932bbc082711ddcfdfbc4f", "", """
config.json 2257 3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807
model.bin 1527906378 9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae
tokenizer.json 2203239 fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab
vocabulary.txt 459861 34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913
"""),
    "whisper-medium/mlx":
        _hf(
            "mlx-community/whisper-medium-mlx",
            "7fc08c4eac4c316526498f147dfdee6f6303f975", "mlx", """
config.json 268 3ff0b3f17a5a3a614327ffd835a3c8f6c78f39cbd39e84dbff4b0ae267c4d2e4
weights.npz 1524924912 10b597c2bcb1bcc38b2d3d24cd4f0885f461a7cd70e8444d6ad5a763ece549ea
"""),
    "whisper-small.en/ct2":
        _hf("Systran/faster-whisper-small.en", "d1d751a5f8271d482d14ca55d9e2deeebbae577f", "", """
config.json 2657 666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae
model.bin 483545366 62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a
tokenizer.json 2128466 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt 422309 ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
"""),
    "whisper-small.en/mlx":
        _hf(
            "mlx-community/whisper-small.en-mlx",
            "52a88bf6e98b114a210c21bb83e22d6e1505cb73", "mlx", """
config.json 266 40028e43687458e79ba89cc16bf14184c5414a5cbc00fd511f8f78d138647afd
weights.npz 481306200 1bb29b030aca711a035f7a084a0eefac6251ecc2bdd356fa748858fbad082f5a
"""),
    "whisper-small/ct2":
        _hf("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", "", """
config.json 2370 b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828
model.bin 483546902 3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671
tokenizer.json 2203239 fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab
vocabulary.txt 459861 34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913
"""),
    "whisper-small/mlx":
        _hf(
            "mlx-community/whisper-small-mlx",
            "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e", "mlx", """
config.json 266 e8f58e638208af66d5d5d67801259dc7a12d199e971967a9f9d33a8e3635668e
weights.npz 481307592 55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5
"""),
    "whisper-tiny.en/ct2":
        _hf("Systran/faster-whisper-tiny.en", "0d3d19a32d3338f10357c0889762bd8d64bbdeba", "", """
config.json 2317 14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5
model.bin 75537502 1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a
tokenizer.json 2128466 929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df
vocabulary.txt 422309 ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf
"""),
    "whisper-tiny.en/mlx":
        _hf(
            "mlx-community/whisper-tiny.en-mlx",
            "5f4dafbb28e62a53c1b10426ff7eed36ca733bf7", "mlx", """
config.json 262 452e616242261333a661bc86db762b3720d6cc7e2eccd3d8e19a631871c26dd9
weights.npz 74417804 4627203f0807d6496dda0d200e893b04ff24c98e73aa51c485c06203a0330b17
"""),
    "whisper-tiny/ct2":
        _hf("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356", "", """
config.json 2249 a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8
model.bin 75538270 dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1
tokenizer.json 2203239 fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab
vocabulary.txt 459861 34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913
"""),
    "whisper-tiny/mlx":
        _hf("mlx-community/whisper-tiny-mlx", "6caf9c55601caafbe6508a8b0d216bdf4783c4e8", "mlx", """
config.json 262 aaff20ce8f69beddee3fe0cc1e08f4e92f58586cb9f12ba00a6f73cbfec1cb1c
weights.npz 74418540 0e03a5993d6eea43b07ee2dcc772b0e4cef5bb227257dacc24bf289387d49186
"""),
})
