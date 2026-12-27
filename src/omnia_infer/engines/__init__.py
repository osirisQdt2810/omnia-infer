"""What answers: one folder per engine, grouped by what the engine does.

    base.py            What every engine must say: where it runs, what it needs, how it is started.
    option_reader.py   Checks the options written for a model against what its engine knows.
    pins.py            The exact version of every outside file, written by a tool.
    platform_build.py  One line per platform an engine runs on, and what to install there.
    registry.py        Finds every engine by looking at the folders.
    requirements.py    The kinds of thing an engine may need installed.
    embeddings/        Engines that turn text into vectors, to compare meanings.
    image/             Engines that draw.
    ocr/               Engines that read the text off a page.
    stt/               Engines that turn speech into text.
    text/              Engines that write text.
    tts/               Engines that speak.
    vad/               Engines that hear whether somebody is speaking.
    worker/            What all engines share inside their own environments.
"""
