"""What answers: one folder per engine, grouped by what the engine does.

    base.py           What every engine must say: where it runs, what it needs, how it is started.
    launch.py         What an engine is given to start: the model, and the environment it is in.
    option_reader.py  Checks the options written for a model against what its engine knows.
    registry.py       Finds every engine by looking at the folders.
    embeddings/       Engines that turn text into vectors, to compare meanings.
    image/            Engines that draw.
    ocr/              Engines that read the text off a page.
    stt/              Engines that turn speech into text.
    text/             Engines that write text.
    tts/              Engines that speak.
    vad/              Engines that hear whether somebody is speaking.
    worker/           What all engines share inside their own environments.
    builds/           What an engine needs on each kind of machine.
    extension.py      Our own code inside somebody else's engine: is it there, and how to start it.
"""
